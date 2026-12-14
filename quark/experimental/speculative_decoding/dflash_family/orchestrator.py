#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Phase sequencing of one DFlash-family (DSpark or DFlash2) run: data, controls, gate, train, export, eval, report.

The plan's order and gates are enforced; every side effect goes through :class:`Runtime` and :class:`TrainBackend`,
so the phases are unit-testable."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from quark.experimental.speculative_decoding.config import DFLASH_EVAL_SUITES, DFLASH_FAMILY_PHASES, DFLASH_STAGE_NAME
from quark.experimental.speculative_decoding.dflash_family import (
    find_assets,
    geometry,
    lineage,
    pins,
    serving,
    setup_env,
    targets,
    train_config,
)
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    GB,
    LABEL_ROLE,
    CommandRunner,
    ContainerState,
    DiskGateResult,
    GpuLoadReport,
    Mount,
    RunIdentity,
    ServerStartupError,
    allocate_ports,
    check_external_gpu_load,
    cleanup_run_containers,
    container_logs,
    current_user,
    disk_gate,
    docker_run_argv,
    ensure_name_available,
    host_render_gid,
    image_env,
    new_run_id,
    prepend_pythonpath,
    remove_container,
    run_command,
    utc_timestamp,
    wait_container,
)
from quark.experimental.speculative_decoding.dflash_family.serving import DraftSpec, ServerConfig, ServerHandle
from quark.experimental.speculative_decoding.dflash_family.settings import ResolvedRun, pin_train_rows, resolve
from quark.experimental.speculative_decoding.dflash_family.targets import TargetSpec
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

REPORT_SCHEMA = "dflash_family_report_v1"
GATE_SPEC_SCHEMA = "dflash_family_gate_spec_v1"
PHASES: tuple[str, ...] = DFLASH_FAMILY_PHASES
#: Environment variable restricting the run to some GPUs of the node (``"4,5,6,7"``).
NODE_GPUS_ENV = "QSD_NODE_GPUS"


def _node_gpus(value: str | None) -> tuple[int, ...]:
    """The node GPUs this process may use: all 8, or the comma-separated ids of :data:`NODE_GPUS_ENV`."""
    if not value:
        return tuple(range(8))
    gpus = tuple(int(item) for item in value.split(","))
    if not gpus or len(set(gpus)) != len(gpus) or any(not 0 <= gpu < 8 for gpu in gpus):
        raise ValueError(f"{NODE_GPUS_ENV}={value!r} must list distinct GPU ids in 0..7")
    return gpus


#: Training takes the first ``world_size`` of them and every eval/control server one of them; GPUs
#: outside it (another user's work) are never used, checked or counted.
NODE_GPUS: tuple[int, ...] = _node_gpus(os.environ.get(NODE_GPUS_ENV))
#: One generation server per GPU of the node (of those this run may use).
NUM_GEN_SERVERS = len(NODE_GPUS)
#: Generate past the prefix: finalize drops non-stop/think/short/over-length rows.
GEN_OVERSHOOT = 1.04
GEN_MIN_EXTRA_ROWS = 64
GEN_MAX_ROUNDS = 4
#: Preferred GPU of the sequential eval/control servers; baseline and draft always share one GPU.
EVAL_GPU = NODE_GPUS[0]
#: Same scheduler capacity for every eval server of both arms.
EVAL_MAX_NUM_SEQS = 64
#: Concurrency of the untimed acceptance-length pass (frozen into the Gate Spec).
QUALITY_CONCURRENCY = 16
#: A/A calibration pairs per concurrency before the ABBA rounds.
AA_ROUNDS = 2
#: Attempts per timing window before the speed pass gives up.
WINDOW_ATTEMPTS = 3
#: An inconclusive speed decision (within 2 sigma of A/A noise below the floor) gets more
#: ABBA rounds, two at a time (one AB, one BA), up to this multiple of the minimum rounds
#: (the frozen Gate Spec's ``speed.inconclusive_extension`` when it records one).
SPEED_EXTENSION_ROUNDS = 2
SPEED_MAX_ROUNDS_FACTOR = 2
#: Prompts of the eager-mode load probe that precedes the graph-mode eval passes.
EAGER_PROBE_LIMIT = 16
#: Report-only GSM8K at T=1 (plan: "T=1 accuracy is only reported"): samples per question.
GSM8K_T1_SAMPLES = 2

CONTROLS_SCHEMA = "dflash_family_controls_v1"
SERVING_BACKENDS_SCHEMA = "dflash_family_serving_backends_v1"
#: Step and report statuses that count as passed (a warning is recorded, never hidden).
CONTROL_PASSED = ("pass", "warn")
#: Runtime calibration candidates: each target attention backend with
#: ``VLLM_ROCM_USE_AITER`` 0 and 1, for the baseline and the speculative arm
#: (whose draft always runs ``TRITON_ATTN``).
CALIBRATION_BACKENDS: tuple[str, ...] = ("ROCM_ATTN", "TRITON_ATTN", "ROCM_AITER_UNIFIED_ATTN")
CALIBRATION_AITER: tuple[bool, ...] = (False, True)
CALIBRATION_CONCURRENCY: tuple[int, ...] = (1, 8, 32)
#: Short calibration windows: the first N speed prompts per concurrency, capped output.
CALIBRATION_PROMPTS: Mapping[int, int] = {1: 16, 8: 64, 32: 128}
CALIBRATION_MAX_TOKENS = 512
#: A speculative candidate whose AL falls below this fraction of the best
#: candidate's AL at the same concurrency is not legal (the draft degrades there).
CALIBRATION_MIN_AL_FRACTION = 0.9
#: Scores within this fraction of the best tie; ties prefer ``VLLM_ROCM_USE_AITER=0`` (AITER changes numerics).
CALIBRATION_TIE_FRACTION = 0.01
#: The round-tripped official draft carries bitwise-identical weights, so its
#: served control-subset AL may differ from the direct one by scheduling noise only.
ROUNDTRIP_AL_TOLERANCE = 0.02
#: Forward-only TorchSpec eval of the official weights on the frozen dev set: ``(1 + eval/simulated_acc_len)
#: / served control-subset AL``. Outside the fail band the objective or taps disagree with vLLM; outside
#: the warn band it is recorded for review. The prompt sets differ, so it is a fidelity check, not equality.
FORWARD_EVAL_FAIL_BAND = (0.7, 1.3)
FORWARD_EVAL_WARN_BAND = (0.85, 1.15)
#: TorchSpec requires a positive learning rate; one AdamW step at 1e-12 cannot
#: move an fp32 master initialized from BF16 weights by half a BF16 ulp.
FORWARD_EVAL_LR = 1e-12
FORWARD_EVAL_TIMEOUT_S = 3 * 3600.0
#: Ray's CPU view in the forward-only control (the training containers' cap).
FORWARD_EVAL_RAY_CPUS = 64
#: ``docker run`` flags of a TorchSpec GPU job beyond the GPU device flags (as the training container).
GPU_JOB_DOCKER_ARGS: tuple[str, ...] = ("--cap-add=SYS_PTRACE",)
#: Seed of the untrained export probe's init-only weights.
UNTRAINED_PROBE_SEED = 0
#: Single-GPU hard gate: timed steps, the short sequence length, and its timeout.
#: The fixed-batch overfit check needs 8 steps; fewer show loss spikes.
GPU_GATE_STEPS = 8
GPU_GATE_SHORT_SEQ_LEN = 1024
GPU_GATE_TIMEOUT_S = 3600.0
#: AL grid of the synthetic DFlash2 ``S(AL, C)`` runtime curve.
S_CURVE_AL_GRID: tuple[float, ...] = tuple(1.0 + 0.5 * step for step in range(15))

# Predicted peak writes per phase; checkpoint size is 2 B x params + 12 B x trainable params.
_DATA_FIXED_BYTES = 10 * GB
_DATA_BYTES_PER_ROW = 24_000
_CHECKPOINT_BYTES = 10 * GB
_MODEL_ONLY_BYTES = 2 * GB
_LOG_CACHE_BYTES = 15 * GB
_EXPORT_BYTES = 3 * GB
_GATE_BYTES = 6 * GB
_EVAL_BYTES = 10 * GB
# TorchSpec's eval hidden-state cache (written before step 1 under <cache_dir>/eval_cache/<key>),
# sized per dev token. Pretokenized Parquet never gets a tokenized cache.
_EVAL_CACHE_BYTES_PER_TOKEN = 31_000
_EVAL_CACHE_FALLBACK_BYTES = 32 * GB
# Controls: two published drafts (~2.8 GB each), round-trip and untrained exports, and the forward-only
# run's single save (~10 GB, pruned afterwards) plus its caches.
_CONTROLS_BYTES = 40 * GB + _EVAL_CACHE_FALLBACK_BYTES


def _draft_bytes_scale(resolved: ResolvedRun) -> float:
    """Draft checkpoint/export sizes relative to Qwen3-4B's (embedding-sized tensors dominate)."""
    geometry, base = resolved.target.geometry, targets.QWEN3_4B.geometry
    return max(1.0, geometry.hidden_size * geometry.vocab_size / (base.hidden_size * base.vocab_size))


def _hidden_bytes_scale(resolved: ResolvedRun) -> float:
    """Hidden-state cache sizes relative to Qwen3-4B's (taps x hidden size per token)."""
    return max(1.0, resolved.target.geometry.hidden_size / targets.QWEN3_4B.geometry.hidden_size)


class OrchestratorError(RuntimeError):
    """A DFlash-family run cannot proceed; the message names the fix."""


class ApprovalRequired(OrchestratorError):
    """A run needs the user's approval first: a frozen mixture or a GPU-hour quota."""


class ControlsIsolationError(OrchestratorError):
    """Something under ``controls/`` (or a warm start) was about to become a training input."""


class JobFailed(OrchestratorError):
    """A tool container failed (a crash or usage error, not a measured verdict)."""


# --------------------------------------------------------------------------- runtime (side effects)


@dataclass(frozen=True)
class ContainerJob:
    """One short-lived tool container of a phase."""

    role: str
    image: str
    command: tuple[str, ...]
    mounts: tuple[Mount, ...] = ()
    network: str = "none"
    env: Mapping[str, str] = field(default_factory=dict)
    entrypoint: str = "python3"
    log_path: Path | None = None
    timeout_s: float | None = None
    # Outputs belong to the invoking user (not root), so the run tree stays theirs.
    run_as_user: bool = True
    # Host GPU indices for a GPU job (e.g. the forward-only control); empty = CPU only.
    gpus: tuple[int, ...] = ()
    # Extra ``docker run`` flags (e.g. ``--cap-add=SYS_PTRACE`` for a TorchSpec GPU job).
    extra_args: tuple[str, ...] = ()
    # Host paths (mounted at the same path) put in front of the image's own ``PYTHONPATH``.
    pythonpath: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobResult:
    role: str
    exit_code: int
    argv: tuple[str, ...] = ()
    log_path: str | None = None


class Runtime(Protocol):
    """Every side effect of an orchestrated run: containers, servers, GPUs, disk, ports."""

    def gpu_check(self, identity: RunIdentity, gpus: Sequence[int]) -> GpuLoadReport: ...

    def disk_gate(self, path: Path, peak_bytes: int, *, phase: str, report_path: Path) -> DiskGateResult: ...

    def allocate_ports(self, count: int) -> list[int]: ...

    def run_job(self, identity: RunIdentity, job: ContainerJob) -> JobResult: ...

    def launch_server(
        self, identity: RunIdentity, config: ServerConfig, *, image: str, model_dir: Path, draft_dir: Path | None
    ) -> ServerHandle: ...

    def wait_ready(self, identity: RunIdentity, handle: ServerHandle) -> None: ...

    def server_log(self, handle: ServerHandle) -> str: ...

    def stop_server(self, identity: RunIdentity, handle: ServerHandle, log_path: Path | None) -> None: ...

    def cleanup(self, identity: RunIdentity) -> list[str]: ...


class DockerRuntime:
    """The production :class:`Runtime`: Docker on this host."""

    def __init__(
        self, *, runner: CommandRunner = run_command, ready_timeout_s: float = 1800.0, render_gid: int | None = None
    ) -> None:
        self.runner = runner
        self.ready_timeout_s = ready_timeout_s
        self._render_gid = render_gid

    @property
    def render_gid(self) -> int:
        if self._render_gid is None:
            self._render_gid = host_render_gid()
        return self._render_gid

    def gpu_check(self, identity: RunIdentity, gpus: Sequence[int]) -> GpuLoadReport:
        return check_external_gpu_load(identity, gpus=gpus, runner=self.runner)

    def disk_gate(self, path: Path, peak_bytes: int, *, phase: str, report_path: Path) -> DiskGateResult:
        return disk_gate(path, peak_bytes, phase=phase, report_path=report_path)

    def allocate_ports(self, count: int) -> list[int]:
        return allocate_ports(count, runner=self.runner)

    def run_job(self, identity: RunIdentity, job: ContainerJob) -> JobResult:
        env = dict(job.env)
        user = None
        if job.run_as_user:
            user = f"{os.getuid()}:{os.getgid()}"
            env.setdefault("HOME", tempfile.gettempdir())
            # The image has no passwd entry for the host uid: without USER/LOGNAME,
            # getpass.getuser() (torch._inductor's default cache dir, imported by
            # every TorchSpec tool) raises KeyError('getpwuid(): uid not found').
            env.setdefault("USER", current_user())
            env.setdefault("LOGNAME", current_user())
        if job.pythonpath:
            # The image's own PYTHONPATH carries amd_smi; TorchSpec and the runner assets are only on the path
            # through this variable (they are mounted at their host paths, not installed in the image).
            env["PYTHONPATH"] = prepend_pythonpath(
                image_env(job.image, runner=self.runner).get("PYTHONPATH", ""), *job.pythonpath
            )
        argv = docker_run_argv(
            identity,
            job.role,
            job.image,
            command=job.command,
            entrypoint=job.entrypoint,
            gpus=list(job.gpus) if job.gpus else None,
            render_gid=self.render_gid if job.gpus else None,
            mounts=job.mounts,
            env=env,
            network="host" if job.gpus else job.network,
            user=user,
            extra_args=job.extra_args,
        )
        name = identity.container_name(job.role)
        ensure_name_available(name, identity, runner=self.runner)
        started = self.runner(argv).check(f"starting {name}")
        container = started.stdout.strip().splitlines()[-1] if started.stdout.strip() else name
        try:
            code = wait_container(container, runner=self.runner, timeout=job.timeout_s)
        finally:
            if job.log_path is not None:
                job.log_path.parent.mkdir(parents=True, exist_ok=True)
                job.log_path.write_text(container_logs(container, runner=self.runner), encoding="utf-8")
            remove_container(container, identity, runner=self.runner)
        if job.gpus:
            # Only this job's own processes count; a finished job is never discarded over VRAM
            # (foreign load is the next GPU check's business, and nothing is ever killed).
            try:
                serving.wait_vram_released(job.gpus, container_id=container)
            except serving.VramNotReleasedError as error:
                logger.warning("%s finished, but %s", name, error)
        return JobResult(job.role, code, tuple(argv), None if job.log_path is None else str(job.log_path))

    def launch_server(
        self, identity: RunIdentity, config: ServerConfig, *, image: str, model_dir: Path, draft_dir: Path | None
    ) -> ServerHandle:
        return serving.launch_server(
            config,
            identity,
            image=image,
            render_gid=self.render_gid,
            model_dir=model_dir,
            draft_dir=None if draft_dir is None else str(draft_dir),
            runner=self.runner,
        )

    def wait_ready(self, identity: RunIdentity, handle: ServerHandle) -> None:
        serving.wait_server_ready(handle, identity, runner=self.runner, timeout_s=self.ready_timeout_s)

    def server_log(self, handle: ServerHandle) -> str:
        return serving.server_logs(handle, runner=self.runner)

    def stop_server(self, identity: RunIdentity, handle: ServerHandle, log_path: Path | None) -> None:
        # docker stop -t 30, then a retried removal; the next server on this GPU
        # starts only after the dying engine released its VRAM (< 2 GB).
        serving.stop_server(handle, identity, runner=self.runner, log_path=log_path)
        # Wait for this server's own dying engine only: foreign VRAM never fails a stop (the
        # window after-check and the next start's GPU check void or refuse instead).
        serving.wait_vram_released([handle.config.gpu], container_id=handle.container_id or None)

    def cleanup(self, identity: RunIdentity) -> list[str]:
        """Remove the run's containers, except a training container that is still running.

        The next run re-attaches to it; removing it would lose every step since the last checkpoint."""
        from quark.experimental.speculative_decoding.dflash_family.training import TRAIN_ROLE

        def still_training(state: ContainerState) -> bool:
            if state.labels.get(LABEL_ROLE) != TRAIN_ROLE or not state.running:
                return False
            logger.warning(
                "leaving training container %s running: rerun the same command to re-attach to it, or stop it "
                "with 'docker stop %s'",
                state.name,
                state.name,
            )
            return True

        return cleanup_run_containers(identity, runner=self.runner, keep=still_training)


# --------------------------------------------------------------------------- artifacts and context


@dataclass(frozen=True)
class DataArtifacts:
    """Frozen, content-addressed training/eval inputs of one run (``data_manifest.json``)."""

    manifest: Path
    manifest_sha256: str
    train_parquet: Path
    train_sha256: str
    train_rows: int
    dev_parquet: Path
    dev_sha256: str
    dev_rows: int
    pool_manifest_sha256: str | None = None


@dataclass(frozen=True)
class GateArtifacts:
    spec_path: Path
    spec_sha256: str
    spec: Mapping[str, Any]


@dataclass(frozen=True)
class TrainOutcome:
    """What a finished (or located) lineage stage hands to export and the report."""

    lineage_id: str
    stage_dir: Path
    final_checkpoint: Path
    checkpoint_sha256: str
    draft_config: Path
    draft_config_sha256: str
    train_config: Path
    train_config_sha256: str
    aux_layers: tuple[int, ...]
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExportArtifacts:
    export_dir: Path
    content_sha256: str
    manifest: Mapping[str, Any]
    validation_report: Path


@dataclass
class RunContext:
    """State of one ``run()`` invocation, shared by the phases."""

    resolved: ResolvedRun
    identity: RunIdentity
    runtime: Runtime
    train_backend: TrainBackend
    setup: Mapping[str, Any]
    assets: Path
    report: dict[str, Any]
    lineage_id: str | None = None
    data: DataArtifacts | None = None
    gate: GateArtifacts | None = None
    train: TrainOutcome | None = None
    export: ExportArtifacts | None = None
    eval_summary: dict[str, Any] | None = None
    #: The frozen ``controls/controls_report.json`` (with its sha256) once the controls passed.
    controls: dict[str, Any] | None = None
    servers: list[dict[str, Any]] = field(default_factory=list)
    #: The one physical GPU this session serves eval/control arms on (see :func:`select_eval_gpu`).
    eval_gpu: int | None = None
    #: The gate suite was fetched, built and verified in this run (controls and gate share it).
    suite_ready: bool = False
    #: Control steps this run (re)ran instead of reusing a passed result with the same inputs.
    controls_rerun: list[str] = field(default_factory=list)
    #: The controls phase's disk gate and GPU fail-fast ran (before the first step that runs).
    controls_preflight: bool = False

    @property
    def method(self) -> str:
        return self.resolved.method

    @property
    def run_dir(self) -> Path:
        """``RUN_ROOT/<method>/runs/<run_id>``: this invocation's logs, results and report."""
        return self.resolved.paths.method_root / "runs" / self.identity.run_id

    @property
    def alert_path(self) -> Path:
        """``RUN_ROOT/<method>/ALERT.json``: written by the training watchdog; every launch refuses while it exists."""
        return self.resolved.paths.alert_path

    @property
    def base_image(self) -> str:
        """Pristine pinned vLLM image (generation, baseline, speculative and control servers)."""
        return str(self.setup["base_image"]["image_id"])

    @property
    def train_image(self) -> str:
        """Derived image with TorchSpec's locked dependencies (training, export, pyarrow tools)."""
        return str(self.setup["derived_image"]["image_id"])

    @property
    def torchspec_dir(self) -> Path:
        return Path(str(self.setup["torchspec"]["path"]))

    @property
    def model_dir(self) -> Path:
        return self.resolved.paths.base_model_dir

    @property
    def model_mount(self) -> str:
        """Container path of the target snapshot (mounted at its own host path)."""
        return str(self.model_dir.resolve())

    @property
    def scripts_dir(self) -> Path:
        return self.assets / "dflash_family" / "common" / "scripts"

    @property
    def gate_dir(self) -> Path:
        return self.resolved.paths.gate_dir

    @property
    def stage_dir(self) -> Path | None:
        if self.lineage_id is None:
            return None
        return self.resolved.paths.lineage_root(self.lineage_id) / "stages" / DFLASH_STAGE_NAME


class TrainBackend(Protocol):
    """Runs or locates one lineage stage (lineage/geometry/train_config, training/watchdog)."""

    def run_stage(self, ctx: RunContext) -> TrainOutcome: ...

    def locate_stage(self, ctx: RunContext) -> TrainOutcome: ...


# --------------------------------------------------------------------------- helpers


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise OrchestratorError(f"{path} must hold a JSON object")
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomic JSON write; returns the sha256 of the bytes written."""
    data = (json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _same_path(path: Path, read_only: bool = True) -> Mount:
    """Mount a host path at the same path in the container (the run-tree convention of ``LaunchPaths``)."""
    resolved = str(Path(path).resolve())
    return Mount(resolved, resolved, read_only=read_only)


def _is_within(path: Path, root: Path) -> bool:
    resolved, base = Path(path).resolve(), Path(root).resolve()
    return resolved == base or base in resolved.parents


def _relative(path: Path | str | None, root: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(Path(str(path)).resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def assert_outside_controls(paths: Iterable[str | Path | None], controls_dir: Path, what: str) -> None:
    """Refuse any path that resolves into ``controls/``: public drafts never train."""
    offending = [str(p) for p in paths if p not in (None, "") and _is_within(Path(str(p)), controls_dir)]
    if offending:
        raise ControlsIsolationError(
            f"{what} reads from {controls_dir}: {', '.join(offending)}. Public drafts and round-trip artifacts are "
            "controls only and never a training input; point the run at its own data and lineage."
        )


def training_inputs_from_yaml(rendered: Mapping[str, Any]) -> dict[str, Any]:
    """The input paths of a rendered TorchSpec config (all must stay outside ``controls/``)."""
    model = rendered.get("model") or {}
    dataset = rendered.get("dataset") or {}
    training = rendered.get("training") or {}
    return {
        "model.initial_draft_model_path": model.get("initial_draft_model_path"),
        "model.draft_model_config": model.get("draft_model_config"),
        "dataset.train_data_path": dataset.get("train_data_path"),
        "dataset.eval_data_path": dataset.get("eval_data_path"),
        "training.load_path": training.get("load_path"),
    }


def check_training_inputs(rendered: Mapping[str, Any], controls_dir: Path) -> None:
    """Cold start + controls isolation on a rendered TorchSpec config."""
    inputs = training_inputs_from_yaml(rendered)
    initial = inputs["model.initial_draft_model_path"]
    if initial not in (None, ""):
        raise ControlsIsolationError(
            f"model.initial_draft_model_path={initial!r}: DSpark and DFlash2 are cold start only; the training config "
            "must leave it null"
        )
    assert_outside_controls(inputs.values(), controls_dir, "the TorchSpec training config")


def generation_end(rows: int, pool_size: int) -> int:
    """First pool rank *not* generated for ``rows`` kept rows (with drop overshoot)."""
    return min(pool_size, math.ceil(rows * GEN_OVERSHOOT) + GEN_MIN_EXTRA_ROWS)


def predicted_peak_bytes(
    phase: str,
    resolved: ResolvedRun,
    *,
    generation_rows: int | None = None,
    eval_cache_bytes: int | None = None,
) -> int:
    """Conservative estimate of what ``phase`` writes to the run filesystem (disk-gate input).

    ``eval_cache_bytes`` is the eval hidden-state cache still to be written; ``None`` assumes the full dev set."""
    rows = resolved.stage.train_rows
    if phase == "data":
        generated = generation_rows if generation_rows is not None else generation_end(rows, resolved.data.pool_size)
        return _DATA_FIXED_BYTES + generated * _DATA_BYTES_PER_ROW
    if phase == "gate":
        return _GATE_BYTES
    draft, hidden = _draft_bytes_scale(resolved), _hidden_bytes_scale(resolved)
    if phase == "controls":
        if resolved.target.official_control(resolved.method) is None:
            # No public drafts, round trip or forward-only run: the untrained checkpoint and its export.
            return math.ceil((_CHECKPOINT_BYTES + _EXPORT_BYTES) * draft)
        return math.ceil((_CONTROLS_BYTES - _EVAL_CACHE_FALLBACK_BYTES) * draft + _EVAL_CACHE_FALLBACK_BYTES * hidden)
    if phase == "train":
        # 2 newest complete + 1 being written + stage-final, 4 model-only
        # candidates, the eval hidden-state cache, logs and compile caches.
        cache = _EVAL_CACHE_FALLBACK_BYTES * hidden if eval_cache_bytes is None else eval_cache_bytes
        return math.ceil(4 * (_CHECKPOINT_BYTES + _MODEL_ONLY_BYTES) * draft + cache + _LOG_CACHE_BYTES)
    if phase == "export":
        return math.ceil(2 * _EXPORT_BYTES * draft)
    if phase == "eval":
        return _EVAL_BYTES
    return GB


# --------------------------------------------------------------------------- gate verdicts


def gate_verdicts(summary: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """``{quality|correctness|speed: {verdict, detail}}`` from a ``bench_spec.py aggregate`` section."""
    if not summary:
        return {}
    overall = summary.get("overall") or {}
    out: dict[str, dict[str, Any]] = {}
    for name, key in (("quality", "q"), ("correctness", "c"), ("speed", "s")):
        section = summary.get(key)
        verdict = overall.get(key) if isinstance(overall, Mapping) else None
        if verdict is None and isinstance(section, Mapping):
            verdict = section.get("status")
        if verdict is not None:
            out[name] = {"verdict": str(verdict), "detail": section if isinstance(section, Mapping) else None}
    return out


def _verdict(report: Mapping[str, Any], gate: str) -> str | None:
    entry = (report.get("gates") or {}).get(gate)
    if isinstance(entry, Mapping) and entry.get("verdict") is not None:
        return str(entry["verdict"])
    return None


# --------------------------------------------------------------------------- preflight


def _require_gpus(ctx: RunContext, label: str, gpus: Sequence[int]) -> GpuLoadReport:
    report = ctx.runtime.gpu_check(ctx.identity, gpus)
    ctx.report["gpu_checks"].append({"label": label, **report.to_dict()})
    if not report.ok:
        raise OrchestratorError(f"before {label}: {report.summary()}; not starting (nothing was killed)")
    return report


def _disk(
    ctx: RunContext, phase: str, *, generation_rows: int | None = None, eval_cache_bytes: int | None = None
) -> None:
    peak = predicted_peak_bytes(phase, ctx.resolved, generation_rows=generation_rows, eval_cache_bytes=eval_cache_bytes)
    result = ctx.runtime.disk_gate(
        ctx.resolved.paths.method_root, peak, phase=phase, report_path=ctx.run_dir / f"disk_gate_{phase}.json"
    )
    ctx.report["disk_gates"].append(result.to_dict())


def select_eval_gpu(ctx: RunContext, label: str) -> int:
    """The session's eval GPU: :data:`EVAL_GPU` when free of foreign load, else the first free one.

    Chosen once per run so every arm and timing window uses the same GPU."""
    if ctx.eval_gpu is not None:
        _require_gpus(ctx, label, [ctx.eval_gpu])
        return ctx.eval_gpu
    for gpu in (EVAL_GPU, *(g for g in NODE_GPUS if g != EVAL_GPU)):
        report = ctx.runtime.gpu_check(ctx.identity, [gpu])
        ctx.report["gpu_checks"].append({"label": f"{label}:gpu{gpu}", **report.to_dict()})
        if report.ok:
            ctx.eval_gpu = gpu
            ctx.report["eval_gpu"] = gpu
            return gpu
    raise OrchestratorError(f"before {label}: every GPU carries external load; not starting (nothing was killed)")


def _preflight(
    ctx: RunContext,
    phase: str,
    gpus: Sequence[int],
    *,
    generation_rows: int | None = None,
    eval_cache_bytes: int | None = None,
) -> None:
    """Disk gate, then the external GPU load check: both fail closed before a GPU phase."""
    _disk(ctx, phase, generation_rows=generation_rows, eval_cache_bytes=eval_cache_bytes)
    _require_gpus(ctx, phase, gpus)


# --------------------------------------------------------------------------- jobs and servers


def _job(
    ctx: RunContext,
    role: str,
    script: str,
    args: Sequence[str],
    *,
    mounts: Sequence[Mount],
    image: str | None = None,
    network: str = "none",
    env: Mapping[str, str] | None = None,
    log_name: str | None = None,
    ok_codes: Sequence[int] = (0,),
    pythonpath: Sequence[str] = (),
) -> JobResult:
    job = ContainerJob(
        role=role,
        image=image or ctx.base_image,
        command=(str(ctx.scripts_dir.resolve() / script), *args),
        mounts=(_same_path(ctx.scripts_dir), *mounts),
        pythonpath=tuple(pythonpath),
        network=network,
        env=dict(env or {}),
        log_path=ctx.run_dir / "logs" / (log_name or f"{role}.log"),
    )
    result = ctx.runtime.run_job(ctx.identity, job)
    ctx.report["jobs"].append(
        {
            "role": result.role,
            "script": script,
            "args": list(args),
            "exit_code": result.exit_code,
            "log": result.log_path,
        }
    )
    if result.exit_code not in ok_codes:
        raise JobFailed(f"{script} {args[0] if args else ''} exited {result.exit_code}; see {result.log_path}")
    return result


def _bench(
    ctx: RunContext,
    label: str,
    script: str,
    args: Sequence[str],
    out: Path,
    *,
    network: str = "host",
    parse: bool = True,
    image: str | None = None,
    mounts: Sequence[Mount] = (),
    pythonpath: Sequence[str] = (),
) -> tuple[dict[str, Any], bool]:
    """Run a measurement script that writes ``out``; exit 1 means "measured, not ok", 2 means broken.

    ``parse=False`` for non-JSON output; ``gate/`` (read-only) and ``out``'s directory are always mounted."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if _is_within(out.parent, ctx.gate_dir):  # gate-phase measurements land in gate/ itself
        base = [_same_path(ctx.gate_dir, read_only=False)]
    else:
        base = [_same_path(ctx.gate_dir), _same_path(out.parent, read_only=False)]
    result = _job(
        ctx,
        "tool-bench",
        script,
        [*args, "--out", str(out)],
        mounts=[*base, *mounts],
        image=image,
        network=network,
        log_name=f"{label}.log",
        ok_codes=(0, 1),
        pythonpath=pythonpath,
    )
    if not out.is_file():
        raise JobFailed(f"{script} {args[0] if args else ''} wrote no result to {out}; see {result.log_path}")
    return (_read_json(out) if parse else {}), result.exit_code == 0


def _start_server(ctx: RunContext, config: ServerConfig, *, draft_dir: Path | None, log_dir: Path) -> ServerHandle:
    """Launch, wait until provably ours and ready, and require Model Runner V2 in the log."""
    handle = ctx.runtime.launch_server(
        ctx.identity, config, image=ctx.base_image, model_dir=ctx.model_dir, draft_dir=draft_dir
    )
    ctx.servers.append(handle.describe())
    try:
        ctx.runtime.wait_ready(ctx.identity, handle)
        log = ctx.runtime.server_log(handle)
        # Weights, KV pool and token capacity, graph pool: both arms' capacity is part of the report.
        ctx.servers[-1]["memory"] = serving.server_memory(log)
        if serving.V2_RUNNER_MARKER not in log:
            raise OrchestratorError(
                f"{handle.container} does not log {serving.V2_RUNNER_MARKER!r}; the DFlash family needs Model Runner V2"
            )
    except BaseException:
        ctx.runtime.stop_server(ctx.identity, handle, log_dir / f"{config.role}-failed.log")
        raise
    return handle


def _stop(ctx: RunContext, handles: Iterable[ServerHandle], log_dir: Path, suffix: str = "") -> None:
    errors = []
    for handle in handles:
        try:
            ctx.runtime.stop_server(ctx.identity, handle, log_dir / f"{handle.config.role}{suffix}.log")
        except Exception as error:  # keep stopping the rest; report together
            errors.append(f"{handle.container}: {error}")
    if errors:
        raise OrchestratorError("failed to stop servers: " + "; ".join(errors))


def _server_config(
    ctx: RunContext,
    role: str,
    port: int,
    *,
    arm: str,
    mode: str,
    draft_mount: str | None = None,
    backends: Mapping[str, Any] | None = None,
    num_speculative_tokens: int | None = None,
    vllm_method: str | None = None,
) -> ServerConfig:
    """An eval/control server on the session GPU, with target backends from the frozen Gate Spec.

    Only a control (``ctrl``) server may override K or the vLLM method."""
    if backends is None:
        backends = {}
        if ctx.gate is not None:
            backends = (ctx.gate.spec.get("serving") or {}).get("target_backends") or {}
    choice = backends.get(arm) or {}
    speculative = None
    if draft_mount is not None:
        speculative = DraftSpec(
            method=vllm_method or ctx.resolved.vllm_method,
            model=draft_mount,
            num_speculative_tokens=num_speculative_tokens or ctx.resolved.num_speculative_tokens,
            attention_backend=ctx.resolved.serving.draft_attention_backend,
            draft_sample_method="greedy",
        )
    return ServerConfig(
        role=role,
        port=port,
        gpu=EVAL_GPU if ctx.eval_gpu is None else ctx.eval_gpu,
        served_name=ctx.identity.served_name(role),
        model=ctx.model_mount,
        attention_backend=choice.get("attention_backend"),
        aiter=choice.get("aiter"),
        mode=mode,
        speculative=speculative,
        max_model_len=ctx.resolved.serving.max_model_len,
        max_num_seqs=EVAL_MAX_NUM_SEQS,
        target_args=ctx.resolved.target.serve_args,
    )


def _server_args(handle: ServerHandle) -> list[str]:
    return ["--base-url", handle.base_url, "--model", handle.config.served_name]


# --------------------------------------------------------------------------- phase: data


def _data_dirs(ctx: RunContext, root: Path | None = None) -> dict[str, Path]:
    """The data tree of the training mixture (``data/``) or of a draft mixture's pilot (``root``)."""
    root = root or ctx.resolved.paths.data_dir
    return {
        "root": root,
        "pool": root / "pool",
        "gen": root / "gen",
        "gen_dev": root / "gen_dev",
        "final": root / "final",
        "hf_home": ctx.resolved.paths.cache_dir / "hf-home",
    }


def pilot_dir(ctx: RunContext) -> Path:
    """``data/pilot/<manifest sha12>``: the pilot of one draft mixture, never training data."""
    return ctx.resolved.paths.data_dir / "pilot" / ctx.resolved.source_manifest_sha256[:12]


def data_binding_problems(ctx: RunContext, dirs: Mapping[str, Path]) -> list[str]:
    """How the data already under ``dirs`` differs from what this recipe would build.

    The frozen pool is reusable only for the same manifest, seeds, sizes, decontamination mode, generation settings
    and loss-token floor."""
    resolved = ctx.resolved
    data = resolved.data
    problems: list[str] = []

    def differs(label: str, recorded: Any, wanted: Any) -> None:
        if recorded != wanted:
            problems.append(f"{label}: built with {recorded!r}, this recipe needs {wanted!r}")

    pool_manifest = dirs["pool"] / "pool_manifest.json"
    if pool_manifest.is_file():
        manifest = _read_json(pool_manifest)
        source = manifest.get("source_manifest") or {}
        settings = manifest.get("settings") or {}
        differs(
            f"data-source manifest ({data.source_manifest}) sha256",
            source.get("sha256"),
            resolved.source_manifest_sha256,
        )
        differs("data-source manifest algorithm", source.get("algorithm"), resolved.method)
        differs("data.pool_seed", settings.get("seed"), data.pool_seed)
        differs("data.pool_size", settings.get("pool_size_requested"), data.pool_size)
        differs("data.dev_size", settings.get("dev_size_requested"), data.dev_size)
        differs(
            "data.gate_suite_decontamination",
            (manifest.get("decontamination") or {}).get("mode"),
            data.gate_suite_decontamination,
        )
        indexed = manifest.get("gate_index")
        if not isinstance(indexed, Mapping):
            problems.append(
                f"the pool was not decontaminated against every evaluation suite ({', '.join(DFLASH_EVAL_SUITES)})"
            )
        else:
            current = _suite_source_shas(ctx)
            if current is not None:
                differs("evaluation-suite sources", sorted((indexed.get("files") or {}).values()), current)
    for key in ("gen", "gen_dev"):
        generation = dirs[key] / "generation_manifest.json"
        if generation.is_file():
            identity = _read_json(generation).get("identity") or {}
            differs(f"{key} data.generation.seed_base", identity.get("seed_base"), data.generation.seed_base)
            differs(f"{key} data.max_seq_length", identity.get("max_seq_length"), data.max_seq_length)
            differs(f"{key} model.revision", identity.get("model_revision"), resolved.model.revision)
    final = dirs["final"] / "data_manifest.json"
    if final.is_file():
        recorded = _read_json(final).get("settings")
        if isinstance(recorded, Mapping):
            differs("finalize data.max_seq_length", recorded.get("max_seq_length"), data.max_seq_length)
            differs("finalize data.min_loss_tokens", recorded.get("min_loss_tokens"), data.min_loss_tokens)
    return problems


def _require_data_binding(ctx: RunContext, dirs: Mapping[str, Path]) -> None:
    problems = data_binding_problems(ctx, dirs)
    if problems:
        raise OrchestratorError(
            f"the data under {dirs['root']} was built for another recipe ({'; '.join(problems)}). Its ranked pool, "
            "prefixes and dev set are never silently reused for a different mixture or setting: use a new "
            f"training.output_dir (RUN_ROOT), or move {dirs['root']} aside and rerun the data phase."
        )


def _prefix_entry(final_dir: Path, rows: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """``(prefix, dev_file)`` entries of ``data_manifest.json`` when the ``rows`` prefix is written."""
    manifest_path = final_dir / "data_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _read_json(manifest_path)
    prefix = (manifest.get("prefixes") or {}).get(str(rows)) or {}
    dev = manifest.get("dev_file") or {}
    if manifest.get("status") != "ok" or prefix.get("status") != "written" or not dev.get("file"):
        return None
    return prefix, dev


def whole_pool_rows(final_dir: Path) -> int | None:
    """Rows of the whole-pool train file ``finalize_parquet.py --whole-pool`` wrote, or ``None``."""
    manifest_path = final_dir / "data_manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _read_json(manifest_path)
    whole = manifest.get("whole_pool") or {}
    rows = whole.get("rows")
    if manifest.get("status") != "ok" or whole.get("status") != "written" or not isinstance(rows, int) or rows < 1:
        return None
    return rows


def locate_data(ctx: RunContext) -> DataArtifacts | None:
    """The whole finalized pool (the rows of one epoch) and the dev parquet from ``data/final/data_manifest.json``.

    Pins the run's epochs to the kept rows. Refuses data that another recipe built (:func:`data_binding_problems`)."""
    dirs = _data_dirs(ctx)
    manifest_path = dirs["final"] / "data_manifest.json"
    if not manifest_path.is_file():
        return None
    _require_data_binding(ctx, dirs)
    kept = whole_pool_rows(dirs["final"])
    if kept is None:
        return None
    # From here on the run is exactly ``n_epoch`` passes over the kept rows.
    ctx.resolved = pin_train_rows(ctx.resolved, kept)
    entries = _prefix_entry(dirs["final"], kept)
    if entries is None:
        return None
    prefix, dev = entries
    train_path, dev_path = dirs["final"] / str(prefix["file"]), dirs["final"] / str(dev["file"])
    for path, recorded in ((train_path, prefix.get("sha256")), (dev_path, dev.get("sha256"))):
        if not path.is_file():
            raise OrchestratorError(f"{manifest_path} lists {path.name}, which is missing; rerun the data phase")
        if recorded and file_sha256(path) != recorded:
            raise OrchestratorError(f"{path} no longer matches the sha256 recorded in {manifest_path}")
    pool_manifest = dirs["pool"] / "pool_manifest.json"
    return DataArtifacts(
        manifest=manifest_path,
        manifest_sha256=file_sha256(manifest_path),
        train_parquet=train_path,
        train_sha256=str(prefix.get("sha256") or file_sha256(train_path)),
        train_rows=int(prefix.get("rows", 0)),
        dev_parquet=dev_path,
        dev_sha256=str(dev.get("sha256") or file_sha256(dev_path)),
        dev_rows=int(dev.get("rows", 0)),
        pool_manifest_sha256=file_sha256(pool_manifest) if pool_manifest.is_file() else None,
    )


def _ensure_suite_files(ctx: RunContext, suite: str) -> Path:
    """The pinned source files of evaluation ``suite`` (``gate/sources/<suite>/``), fetched once and verified."""
    paths = ctx.resolved.paths
    eval_dir = paths.suite_sources_dir(suite)
    marker = eval_dir / ".qsd_fetched"
    if not marker.is_file():
        paths.gate_root.mkdir(parents=True, exist_ok=True)
        _job(
            ctx,
            "tool-gatefetch",
            "gate_suite.py",
            ["fetch", "--suite", suite, "--out-dir", str(eval_dir)],
            mounts=[_same_path(paths.gate_root, read_only=False)],
            network="host",
        )
        eval_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(utc_timestamp() + "\n", encoding="utf-8")
    return eval_dir


def _suite_source_shas(ctx: RunContext) -> list[str] | None:
    """sha256 of every fetched source file of every evaluation suite, sorted (``None`` until all are fetched)."""
    shas = []
    for suite in DFLASH_EVAL_SUITES:
        eval_dir = ctx.resolved.paths.suite_sources_dir(suite)
        if not (eval_dir / ".qsd_fetched").is_file():
            return None
        shas += [file_sha256(path) for path in sorted(eval_dir.glob("*.jsonl"))]
    return sorted(shas)


def _source_manifest(ctx: RunContext) -> str:
    name = ctx.resolved.data.source_manifest
    if Path(name).is_absolute():
        raise OrchestratorError(
            f"data.source_manifest={name!r}: only packaged manifests are mounted into the data container; add the "
            "reviewed manifest to dflash_family/common/scripts/data_sources/ and reference it by name"
        )
    if not (ctx.scripts_dir / "data_sources" / name).is_file():
        raise OrchestratorError(f"packaged data-source manifest {name} is missing; reinstall amd-quark")
    return str(ctx.scripts_dir.resolve() / "data_sources" / name)


def _mixture_not_frozen(resolved: ResolvedRun) -> ApprovalRequired:
    data = resolved.data
    mixture = f"data.source_manifest={data.source_manifest} is a {resolved.source_manifest_status!r} mixture "
    if data.pilot_size is None:
        return ApprovalRequired(
            f"{mixture}(sha256 {resolved.source_manifest_sha256[:12]}): only a frozen mixture builds data or trains. "
            "Freeze the reviewed mixture as a packaged data-source manifest with 'status: frozen' and name it in "
            "data.source_manifest."
        )
    return ApprovalRequired(
        f"{mixture}(sha256 {resolved.source_manifest_sha256[:12]}): it builds only its {data.pilot_size}-row pilot "
        "(execution.phases=data). Review the pilot, freeze the reviewed mixture as a packaged data-source manifest "
        "with 'status: frozen', name it in data.source_manifest, then build the training data and train."
    )


def check_mixture_frozen(resolved: ResolvedRun) -> None:
    """Training data comes from a frozen data-source mixture only (pilot first, then freeze).

    A ``draft`` mixture can run its pilot and the controls, never training.

    :raises ApprovalRequired: For a ``train`` phase with a mixture that is not frozen."""
    if resolved.source_manifest_status == "frozen" or "train" not in resolved.phases:
        return
    raise _mixture_not_frozen(resolved)


def _phase_data(ctx: RunContext) -> None:
    resolved = ctx.resolved
    if resolved.source_manifest_status != "frozen":
        _phase_pilot(ctx)
        return
    dirs = _data_dirs(ctx)
    _require_data_binding(ctx, dirs)
    existing = locate_data(ctx)
    if existing is not None:
        logger.info("data: reusing the frozen %d-row pool %s", existing.train_rows, existing.train_parquet.name)
        ctx.data = existing
        return
    # An epoch is one pass over the whole pool: every rank is generated (``stage.train_rows`` is the pool size
    # until the finalized pool pins the kept rows).
    rows = resolved.stage.train_rows
    end = generation_end(rows, resolved.data.pool_size)
    # Pool preparation already downloads and writes, so the disk gate comes first.
    _disk(ctx, "data", generation_rows=end)
    _build_data(ctx, dirs, prefix_rows=rows, end=end, prefix_sizes=(), label="data")
    ctx.data = locate_data(ctx)


def _phase_pilot(ctx: RunContext) -> None:
    """The pilot of a draft mixture: its first ``data.pilot_size`` ranks, built aside under ``data/pilot/``.

    It never becomes training data."""
    resolved = ctx.resolved
    data = resolved.data
    if data.pilot_size is None:
        raise ApprovalRequired(
            f"data.source_manifest={data.source_manifest} is a {resolved.source_manifest_status!r} mixture and the "
            "recipe sets no data.pilot_size; freeze the reviewed mixture ('status: frozen') before building data"
        )
    dirs = _data_dirs(ctx, pilot_dir(ctx))
    _require_data_binding(ctx, dirs)
    summary = dirs["final"] / "data_manifest.json"
    if _prefix_entry(dirs["final"], data.pilot_size) is None:
        end = generation_end(data.pilot_size, data.pool_size)
        _disk(ctx, "data", generation_rows=end)
        _build_data(ctx, dirs, prefix_rows=data.pilot_size, end=end, prefix_sizes=(data.pilot_size,), label="pilot")
    else:
        logger.info("data: the %d-row pilot of this draft mixture exists (%s)", data.pilot_size, summary)
    ctx.report["pilot"] = {
        "source_manifest": data.source_manifest,
        "source_manifest_sha256": resolved.source_manifest_sha256,
        "status": resolved.source_manifest_status,
        "rows": data.pilot_size,
        "data_manifest": _relative(summary, resolved.paths.run_root),
        "data_manifest_sha256": file_sha256(summary),
        "next": "review the pilot statistics, then freeze the mixture (status: frozen) under a packaged name",
    }
    logger.warning(
        "data: built the pilot of the draft mixture %s; review %s and freeze the mixture before building training data",
        data.source_manifest,
        summary,
    )


def _build_data(
    ctx: RunContext,
    dirs: Mapping[str, Path],
    *,
    prefix_rows: int,
    end: int,
    prefix_sizes: Sequence[int],
    label: str,
) -> None:
    """Freeze the ranked pool (once), regenerate ranks on-policy and finalize until the pool (``data``) or the
    ``prefix_rows`` prefix (``pilot``) is kept."""
    resolved = ctx.resolved
    for key in ("pool", "gen", "gen_dev", "final", "hf_home"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    data_mount = _same_path(dirs["root"], read_only=False)

    if not (dirs["pool"] / "pool_manifest.json").is_file():
        # The pool is checked against every evaluation suite, so any of them can evaluate the trained draft
        # later: DSpark records hits, DFlash2 removes exact and near duplicates.
        indexes = [_ensure_suite_files(ctx, suite) for suite in DFLASH_EVAL_SUITES]
        _job(
            ctx,
            "tool-pool",
            "prepare_pool.py",
            [
                "--source-manifest",
                _source_manifest(ctx),
                "--out-dir",
                str(dirs["pool"]),
                "--pool-size",
                str(resolved.data.pool_size),
                "--dev-size",
                str(resolved.data.dev_size),
                "--seed",
                str(resolved.data.pool_seed),
                *(item for index in indexes for item in ("--gate-suite-index", str(index))),
                *(["--whole-pool"] if resolved.exact_pool else []),
            ],
            mounts=[
                data_mount,
                *(_same_path(index) for index in indexes),
                _same_path(dirs["hf_home"], read_only=False),
            ],
            network="host",
            env={"HF_HOME": str(dirs["hf_home"]), "HF_HUB_DISABLE_TELEMETRY": "1"},
        )
        _require_data_binding(ctx, dirs)

    _require_gpus(ctx, label, NODE_GPUS)
    generation = resolved.data.generation
    # generate_onpolicy.py takes one served name for all of its servers, so the
    # eight generators share this run-unique name; each one is still verified
    # through its own container labels, port and /metrics label.
    served = f"qsd-{ctx.identity.run_id}-gen"
    log_dir = ctx.run_dir / "logs" / "servers"
    handles: list[ServerHandle] = []
    try:
        for index in range(NUM_GEN_SERVERS):
            gpu = NODE_GPUS[index]
            # Startups are sequential (minutes each): the GPU and the port of each
            # server are checked and taken right before its own launch.
            _require_gpus(ctx, f"{label}:gen{index}", [gpu])
            (port,) = ctx.runtime.allocate_ports(1)
            config = ServerConfig(
                role=f"gen{index}",
                port=port,
                gpu=gpu,
                served_name=served,
                model=ctx.model_mount,
                max_model_len=generation.max_model_len,
                target_args=resolved.target.serve_args,
            )
            handles.append(_start_server(ctx, config, draft_dir=None, log_dir=log_dir))
        servers = ",".join(handle.endpoint for handle in handles)

        def generate(pool: Path, stop: int, out_dir: Path, role: str) -> None:
            _job(
                ctx,
                f"tool-{role}",
                "generate_onpolicy.py",
                [
                    "--pool",
                    str(pool),
                    "--start",
                    "0",
                    "--end",
                    str(stop),
                    "--servers",
                    servers,
                    "--served-model-name",
                    served,
                    "--out-dir",
                    str(out_dir),
                    "--max-seq-length",
                    str(resolved.data.max_seq_length),
                    "--seed-base",
                    str(generation.seed_base),
                    "--concurrency",
                    str(generation.concurrency),
                    "--model-revision",
                    resolved.model.revision,
                    "--image-digest",
                    pins.VLLM_BASE_DIGEST,
                    *generation_sampling_args(generation),
                ],
                mounts=[data_mount],
                network="host",
                log_name=f"{label}-{role}-0-{stop}.log",
            )

        generate(dirs["pool"] / "dev.jsonl", resolved.data.dev_size, dirs["gen_dev"], "gendev")
        for attempt in range(1, GEN_MAX_ROUNDS + 1):
            generate(dirs["pool"] / "pool.jsonl", end, dirs["gen"], "gen")
            _finalize(ctx, dirs, prefix_sizes, whole_pool=label == "data")
            if label == "data":
                if whole_pool_rows(dirs["final"]) is not None:
                    break
            elif _prefix_entry(dirs["final"], prefix_rows) is not None:
                break
            if end >= resolved.data.pool_size or attempt == GEN_MAX_ROUNDS:
                wanted = "the whole pool" if label == "data" else f"{prefix_rows} rows"
                raise OrchestratorError(
                    f"generating ranks [0, {end}) did not yield {wanted}; inspect the drop reasons in "
                    f"{dirs['final'] / 'data_manifest.json'}"
                )
            end = min(resolved.data.pool_size, math.ceil(end * 1.1) + GEN_MIN_EXTRA_ROWS)
            logger.warning("%s: %d rows not reached yet; extending generation to rank %d", label, prefix_rows, end)
    finally:
        _stop(ctx, handles, log_dir)


def generation_sampling_args(generation: Any) -> list[str]:
    """The recipe's sampling, sent on every regeneration request (``generate_onpolicy.py``)."""
    return [
        "--temperature",
        str(generation.temperature),
        "--top-p",
        str(generation.top_p),
        "--top-k",
        str(generation.top_k),
        "--min-p",
        str(generation.min_p),
        "--presence-penalty",
        str(generation.presence_penalty),
        "--frequency-penalty",
        str(generation.frequency_penalty),
        "--repetition-penalty",
        str(generation.repetition_penalty),
    ]


def _finalize(ctx: RunContext, dirs: Mapping[str, Path], prefix_sizes: Sequence[int], *, whole_pool: bool) -> None:
    data = ctx.resolved.data
    _job(
        ctx,
        "tool-final",
        "finalize_parquet.py",
        [
            "--gen-dir",
            str(dirs["gen"]),
            "--pool",
            str(dirs["pool"] / "pool.jsonl"),
            "--dev-gen-dir",
            str(dirs["gen_dev"]),
            *(["--prefix-sizes", ",".join(str(size) for size in prefix_sizes)] if prefix_sizes else []),
            "--max-seq-length",
            str(data.max_seq_length),
            "--min-loss-tokens",
            str(data.min_loss_tokens),
            "--tokenizer",
            ctx.model_mount,
            "--out-dir",
            str(dirs["final"]),
            # The training data is the whole pool, written once every rank is generated.
            *(["--whole-pool"] if whole_pool else []),
        ],
        mounts=[_same_path(dirs["root"], read_only=False), _same_path(ctx.model_dir)],
    )


# --------------------------------------------------------------------------- public controls and serving backends


def _repo_dir_name(prefix: str, repo: str) -> str:
    return f"{prefix}-{repo.split('/')[-1]}"


def public_control(ctx: RunContext) -> tuple[str, str] | None:
    """The target's official DSpark draft ``(repo, revision)`` (``AL_official``), if one exists."""
    if ctx.method != "dspark":
        return None
    return ctx.resolved.target.official_control("dspark")


def _require_public_control(ctx: RunContext) -> tuple[str, str]:
    control = public_control(ctx)
    if control is None:
        raise OrchestratorError(f"{ctx.resolved.target.hf_id} has no public {ctx.method} control draft")
    return control


def official_control_dir(ctx: RunContext) -> Path:
    """Where the official DSpark draft lives: under ``controls/``, never a training input."""
    return ctx.resolved.paths.controls_dir / _repo_dir_name("official", _require_public_control(ctx)[0])


def community_control(ctx: RunContext) -> tuple[str, str] | None:
    """The target's public DFlash2 draft (repo id, revision), or ``None`` when it has none."""
    if ctx.method != "dflash2":
        return None
    return ctx.resolved.target.official_control("dflash2")


def community_control_dir(ctx: RunContext) -> Path:
    """Where the community DFlash2 draft lives (load/serve sanity only), under ``controls/``."""
    control = community_control(ctx)
    assert control is not None
    return ctx.resolved.paths.controls_dir / _repo_dir_name("community", control[0])


#: Written into a finished snapshot: the repo and revision it holds.
SNAPSHOT_MARKER = ".qsd_snapshot.json"


def _move_aside(path: Path) -> Path:
    """Rename ``path`` to ``<name>.stale-<utc>`` (never deleted) and return the new path."""
    stale = path.with_name(f"{path.name}.stale-{utc_timestamp()}")
    counter = 1
    while stale.exists():
        stale = path.with_name(f"{path.name}.stale-{utc_timestamp()}-{counter}")
        counter += 1
    path.rename(stale)
    return stale


def _fetch_snapshot(ctx: RunContext, pin: tuple[str, str], target: Path, label: str) -> Path:
    """Download a pinned Hugging Face snapshot into ``target``; reused only if its marker names this pin."""
    repo, revision = pin
    marker = target / SNAPSHOT_MARKER
    wanted = {"repo": repo, "revision": revision}
    if marker.is_file() and _read_json(marker) == wanted:
        return target
    if target.exists():
        logger.warning(
            "%s: %s holds no finished snapshot of %s@%s; kept as %s",
            label,
            target,
            repo,
            revision,
            _move_aside(target).name,
        )
    # Download beside the target and rename when whole: an interrupted run leaves only ``.partial``.
    partial = target.with_name(f"{target.name}.partial")
    partial.mkdir(parents=True, exist_ok=True)
    hf_home = ctx.resolved.paths.cache_dir / "hf-home"
    hf_home.mkdir(parents=True, exist_ok=True)
    job = ContainerJob(
        role="tool-ctrlfetch",
        image=ctx.base_image,
        command=(
            "-c",
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={repo!r}, revision={revision!r}, local_dir={str(partial)!r})",
        ),
        mounts=(_same_path(partial, read_only=False), _same_path(hf_home, read_only=False)),
        network="host",
        env={"HF_HOME": str(hf_home), "HF_HUB_DISABLE_TELEMETRY": "1"},
        log_path=ctx.run_dir / "logs" / f"{label}_fetch.log",
    )
    result = ctx.runtime.run_job(ctx.identity, job)
    ctx.report["jobs"].append(
        {"role": job.role, "script": "snapshot_download", "repo": repo, "exit_code": result.exit_code}
    )
    if result.exit_code != 0 or not (partial / "config.json").is_file():
        raise OrchestratorError(f"could not fetch {repo}@{revision} into {partial}; see {result.log_path}")
    _write_json(partial / SNAPSHOT_MARKER, wanted)
    partial.rename(target)
    return target


def _ensure_official_control(ctx: RunContext) -> Path:
    return _fetch_snapshot(ctx, _require_public_control(ctx), official_control_dir(ctx), "control")


def native_speculative_tokens(config: Mapping[str, Any]) -> int:
    """The K a Speculators-format draft was trained for (``speculators_config.proposal_methods``)."""
    speculators = config.get("speculators_config")
    methods = speculators.get("proposal_methods") if isinstance(speculators, Mapping) else None
    values = {
        int(method["speculative_tokens"])
        for method in methods or []
        if isinstance(method, Mapping)
        and isinstance(method.get("speculative_tokens"), int)
        and not isinstance(method.get("speculative_tokens"), bool)
    }
    if len(values) != 1 or min(values) < 1:
        raise OrchestratorError(
            f"the community control declares speculative_tokens {sorted(values)} in speculators_config; it is served "
            "only at its single native K"
        )
    return values.pop()


def _frozen_gate(ctx: RunContext) -> GateArtifacts | None:
    spec_path = ctx.gate_dir / "gate_spec.json"
    sidecar = ctx.gate_dir / "gate_spec.sha256"
    if not spec_path.is_file():
        if sidecar.is_file():
            raise OrchestratorError(
                f"{sidecar} records a frozen Gate Spec but {spec_path.name} is missing; restore the frozen file "
                "(its thresholds never change after the freeze, so it is never frozen again)"
            )
        return None
    if not sidecar.is_file():
        raise OrchestratorError(f"{spec_path} has no {sidecar.name}; it was not frozen by this pipeline")
    sha, recorded = file_sha256(spec_path), sidecar.read_text(encoding="utf-8").split()[0]
    if sha != recorded:
        raise OrchestratorError(
            f"{spec_path} changed after it was frozen (sha256 {sha} != {recorded}); Gate Spec thresholds never "
            "change during training. Restore the frozen file."
        )
    spec = _read_json(spec_path)
    if spec.get("schema") != GATE_SPEC_SCHEMA or spec.get("method") != ctx.method:
        raise OrchestratorError(f"{spec_path} is not a {ctx.method} {GATE_SPEC_SCHEMA} file")
    frozen_manifest = (spec.get("suite") or {}).get("manifest_sha256")
    manifest = ctx.gate_dir / "gate_suite_manifest.json"
    if frozen_manifest and (not manifest.is_file() or file_sha256(manifest) != frozen_manifest):
        raise OrchestratorError(
            f"{manifest} is not the gate suite the Gate Spec froze (sha256 {frozen_manifest}); restore it -- the "
            "suite of a frozen Gate Spec never changes"
        )
    target = (spec.get("serving") or {}).get("target_model")
    if isinstance(target, Mapping):
        files = (ctx.setup.get("model") or {}).get("files")
        if target.get("revision") != ctx.resolved.model.revision or (
            target.get("files_sha256") is not None and target.get("files_sha256") != files
        ):
            raise OrchestratorError(
                f"{spec_path} was frozen for the target {target.get('hf_id')}@{target.get('revision')} with other "
                "file hashes than the snapshot this run verified; every session of a frozen Gate Spec measures the "
                "same target"
            )
    return GateArtifacts(spec_path=spec_path, spec_sha256=sha, spec=spec)


def _aiter_flag(value: Any, where: str) -> bool | None:
    """``VLLM_ROCM_USE_AITER`` of a backend choice: 0/1/true/false, or null (derived from the backend)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise OrchestratorError(f"{where}: aiter must be 0, 1, true, false or null, got {value!r}")


def _backend_choice(entry: Any, path: Path, arm: str) -> dict[str, Any]:
    if not isinstance(entry, Mapping) or "attention_backend" not in entry:
        raise OrchestratorError(f"{path} must map {arm} to {{'attention_backend': ..., 'aiter': ...}}")
    backend = entry.get("attention_backend")
    if backend is not None and backend not in serving.TARGET_ATTENTION_BACKENDS:
        raise OrchestratorError(f"{path}: unknown {arm} attention backend {backend!r}")
    return {"attention_backend": backend, "aiter": _aiter_flag(entry.get("aiter"), f"{path} {arm}")}


#: Provenance fields of ``serving_backends.json`` that the Gate Spec records verbatim.
_PROVENANCE_KEYS = (
    "rule",
    "measured_utc",
    "imported_utc",
    "run_id",
    "gpu",
    "spec_draft",
    "candidates_file",
    "candidates_sha256",
    "evidence_file",
    "evidence_sha256",
    "evidence_source",
)


def serving_backends(gate_dir: Path) -> dict[str, Any]:
    """Target backend per arm from ``gate/serving_backends.json`` (calibrated, imported or manual), else vLLM defaults.

    Without a file both arms use the default and the Gate Spec records ``uncalibrated``."""
    path = gate_dir / "serving_backends.json"
    if not path.is_file():
        default = {"attention_backend": None, "aiter": None}
        return {"calibrated": False, "source": "uncalibrated", "baseline": dict(default), "spec": dict(default)}
    value = _read_json(path)
    schema = value.get("schema") == SERVING_BACKENDS_SCHEMA
    out: dict[str, Any] = {
        "calibrated": True,
        "source": str(value.get("source") or "manual") if schema else "manual",
        "source_sha256": file_sha256(path),
    }
    if schema:
        provenance = value.get("provenance") or {}
        out["provenance"] = {key: provenance[key] for key in _PROVENANCE_KEYS if key in provenance}
    for arm in ("baseline", "spec"):
        out[arm] = _backend_choice(value.get(arm), path, arm)
        if out[arm]["attention_backend"] is None:
            raise OrchestratorError(
                f"{path}: the {arm} arm names no attention_backend; vLLM's default is not a calibrated choice "
                "(each arm runs on its measured fastest legal backend). Name the backend, or delete the file and "
                "let the controls phase measure it."
            )
    draft = (value.get("spec") or {}).get("draft_attention_backend")
    if draft not in (None, serving.DRAFT_ATTENTION_BACKEND):
        raise OrchestratorError(f"{path}: the draft attention backend is fixed to {serving.DRAFT_ATTENTION_BACKEND}")
    return out


def import_backends_evidence(path: Path, method: str) -> dict[str, Any]:
    """A ``serving_backends.json`` document built from a recorded runtime calibration.

    Name, sha256 and content are kept as provenance; the Gate Spec records it as ``imported``."""
    if not path.is_file():
        raise OrchestratorError(f"execution.serving_backends_evidence={path} is not a file")
    raw = _read_json(path)
    source = raw.get("source")
    if not isinstance(source, str) or not source.strip():
        raise OrchestratorError(f"{path} must name the measurement it records in a non-empty 'source' field")
    choice = {arm: _backend_choice(raw.get(arm), path, arm) for arm in ("baseline", "spec")}
    for arm, entry in choice.items():
        if entry["attention_backend"] is None:
            raise OrchestratorError(f"{path}: an imported calibration must name the {arm} attention backend")
    draft = (raw.get("spec") or {}).get("draft_attention_backend", serving.DRAFT_ATTENTION_BACKEND)
    if draft != serving.DRAFT_ATTENTION_BACKEND:
        raise OrchestratorError(f"{path}: the draft attention backend is fixed to {serving.DRAFT_ATTENTION_BACKEND}")
    return {
        "schema": SERVING_BACKENDS_SCHEMA,
        "method": method,
        "source": "imported",
        "baseline": choice["baseline"],
        "spec": {**choice["spec"], "draft_attention_backend": serving.DRAFT_ATTENTION_BACKEND},
        "provenance": {
            "rule": "imported from a recorded runtime calibration (execution.serving_backends_evidence)",
            "imported_utc": utc_timestamp(),
            "evidence_file": path.name,
            "evidence_sha256": file_sha256(path),
            "evidence_source": source,
            "evidence": raw,
        },
    }


def _positive(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def select_backends(
    candidates: Sequence[Mapping[str, Any]], *, levels: Sequence[int] = CALIBRATION_CONCURRENCY
) -> dict[str, Any]:
    """The fastest legal target backend per arm among measured candidates.

    Legal: valid windows at every concurrency and speculative AL within :data:`CALIBRATION_MIN_AL_FRACTION` of the best; ties go to ``aiter`` off."""
    annotated = [{**candidate, "reasons": list(candidate.get("reasons") or [])} for candidate in candidates]
    for candidate in annotated:
        for level in levels:
            window = (candidate.get("windows") or {}).get(str(level)) or {}
            if candidate.get("legal") and not (window.get("valid") and _positive(window.get("throughput"))):
                candidate["legal"] = False
                candidate["reasons"].append(f"C{level}: no valid window with a positive throughput")
    for level in levels:
        speculative = [c for c in annotated if c["arm"] == "spec" and c["legal"]]
        best_al = max((float(c["windows"][str(level)].get("al") or 0.0) for c in speculative), default=0.0)
        for candidate in speculative:
            al = float(candidate["windows"][str(level)].get("al") or 0.0)
            if al < CALIBRATION_MIN_AL_FRACTION * best_al:
                candidate["legal"] = False
                candidate["reasons"].append(
                    f"C{level}: AL {al:.3f} < {CALIBRATION_MIN_AL_FRACTION} x the best speculative AL {best_al:.3f}"
                )
    selected: dict[str, Any] = {}
    for arm in ("baseline", "spec"):
        legal = [c for c in annotated if c["arm"] == arm and c["legal"]]
        if not legal:
            reasons = {
                f"{c['attention_backend']}/aiter={int(bool(c['aiter']))}": c["reasons"][:2]
                for c in annotated
                if c["arm"] == arm
            }
            raise OrchestratorError(f"runtime calibration found no legal {arm} target backend: {reasons}")
        best = {level: max(float(c["windows"][str(level)]["throughput"]) for c in legal) for level in levels}
        for candidate in legal:
            ratios = [float(candidate["windows"][str(level)]["throughput"]) / best[level] for level in levels]
            candidate["score"] = math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios))
        top = max(float(c["score"]) for c in legal)
        tied = [c for c in legal if float(c["score"]) >= top * (1.0 - CALIBRATION_TIE_FRACTION)]
        chosen = min(tied, key=lambda c: (bool(c["aiter"]), -float(c["score"])))
        selected[arm] = {
            "attention_backend": chosen["attention_backend"],
            "aiter": bool(chosen["aiter"]),
            "score": round(float(chosen["score"]), 4),
            "throughput": {str(level): chosen["windows"][str(level)]["throughput"] for level in levels},
        }
    return {**selected, "candidates": annotated}


def runtime_curve(
    baseline: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    levels: Sequence[int] = CALIBRATION_CONCURRENCY,
    al_grid: Sequence[float] = S_CURVE_AL_GRID,
) -> dict[str, Any]:
    """Measured speedup and step cost ``rho(C)`` of one speculative arm per concurrency, and ``S(AL, C) = AL / rho(C)``.

    ``rho(C) = AL_measured(C) x baseline_throughput(C) / spec_throughput(C)``: one speculative step in baseline
    decode steps. DSpark measures it with the official draft when the target has one, else (and for DFlash2) with
    the untrained K=7 export."""
    out: dict[str, Any] = {"rho": {}, "measured": {}, "curve": {}}
    for level in levels:
        base = (baseline.get("windows") or {}).get(str(level)) or {}
        draft = (spec.get("windows") or {}).get(str(level)) or {}
        base_tput, spec_tput, al = base.get("throughput"), draft.get("throughput"), draft.get("al")
        if not (_positive(base_tput) and _positive(spec_tput) and _positive(al)):
            out["rho"][str(level)] = None
            continue
        rho = float(al) * float(base_tput) / float(spec_tput)
        out["rho"][str(level)] = round(rho, 4)
        out["measured"][str(level)] = {"al": al, "speedup": round(float(spec_tput) / float(base_tput), 4)}
        out["curve"][str(level)] = {f"{value:.1f}": round(value / rho, 4) for value in al_grid}
    return out


def forward_eval_config(rendered: Mapping[str, Any], *, initial_draft: Path) -> dict[str, Any]:
    """Turn a stage's rendered TorchSpec config into the forward-only control run.
    Only this isolated run sets ``model.initial_draft_model_path``; one optimizer step at :data:`FORWARD_EVAL_LR`.
    """
    cfg: dict[str, Any] = copy.deepcopy(dict(rendered))
    cfg["model"] = {**cfg["model"], "initial_draft_model_path": str(initial_draft)}
    section = dict(cfg["training"])
    section.update(
        {
            "learning_rate": FORWARD_EVAL_LR,
            "min_lr": 0.0,
            "num_train_steps": 1,
            "lr_total_steps": 1,
            "save_interval": 1,
            "save_per_epoch": False,
            "max_checkpoints": 0,
            "continual_training": False,
            "load_path": None,
        }
    )
    if "num_epochs" in section:
        section["num_epochs"] = 1
    cfg["training"] = section
    for value in cfg.values():
        if isinstance(value, dict) and "eval_interval" in value:
            value["eval_interval"] = 1
    return cfg


def forward_eval_verdict(summary: Mapping[str, Any], served_al: float | None) -> dict[str, Any]:
    """Compare the forward-only eval of the official weights with their served AL."""
    metrics = dict(summary.get("eval") or {})
    problems = [str(problem) for problem in summary.get("problems") or []]
    simulated = metrics.get("simulated_acc_len")
    al_simulated = ratio = None
    if summary.get("status") != "pass":
        status = "fail"
    elif not _positive(served_al) or not isinstance(simulated, int | float) or not math.isfinite(simulated):
        status = "fail"
        problems.append(f"cannot compare simulated_acc_len={simulated!r} with the served AL {served_al!r}")
    else:
        assert served_al is not None
        al_simulated = 1.0 + float(simulated)
        ratio = al_simulated / float(served_al)
        if not FORWARD_EVAL_FAIL_BAND[0] <= ratio <= FORWARD_EVAL_FAIL_BAND[1]:
            status = "fail"
        elif not FORWARD_EVAL_WARN_BAND[0] <= ratio <= FORWARD_EVAL_WARN_BAND[1]:
            status = "warn"
        else:
            status = "pass"
        if status != "pass":
            problems.append(
                f"(1 + eval/simulated_acc_len) / served AL = {ratio:.3f} is outside "
                f"{FORWARD_EVAL_WARN_BAND if status == 'warn' else FORWARD_EVAL_FAIL_BAND}"
            )
    return {
        "status": status,
        "problems": problems,
        "eval": metrics,
        "al_simulated": al_simulated,
        "served_al": served_al,
        "ratio": ratio,
        "fail_band": list(FORWARD_EVAL_FAIL_BAND),
        "warn_band": list(FORWARD_EVAL_WARN_BAND),
    }


def _sampling_args(sampling: Mapping[str, Any]) -> list[str]:
    """Explicit ``--temperature/--top-p/--top-k/--min-p`` for a bench_spec pass."""
    return [
        "--temperature",
        str(float(sampling["temperature"])),
        "--top-p",
        str(float(sampling["top_p"])),
        "--top-k",
        str(int(sampling["top_k"])),
        "--min-p",
        str(float(sampling["min_p"])),
    ]


def responses_path(out: Path) -> Path:
    """Where a quality pass archives its per-request records (text, finish reason, spec metrics)."""
    return out.with_name(f"{out.stem}.responses.jsonl")


def _archive(ctx: RunContext, path: Path, kind: str) -> None:
    """Record an archived per-request file (run-root-relative path and sha256) in the report."""
    if path.is_file():
        rows = sum(1 for _ in path.open(encoding="utf-8"))
        ctx.report.setdefault("archives", []).append(
            {
                "kind": kind,
                "path": _relative(path, ctx.resolved.paths.run_root),
                "sha256": file_sha256(path),
                "rows": rows,
            }
        )


def _quality(
    ctx: RunContext,
    handle: ServerHandle,
    prompts: Path,
    out: Path,
    *,
    concurrency: int,
    limit: int | None = None,
    sampling: Mapping[str, Any] | None = None,
    multi_turn: bool = False,
) -> tuple[dict[str, Any], bool]:
    """One ``bench_spec.py quality`` pass; per-request records are archived next to ``out``.

    ``sampling`` defaults to the frozen T=0 gate sampling; ``multi_turn`` runs every user turn of a conversation."""
    gate = ctx.resolved.gate
    args = ["quality", *_server_args(handle)]
    args += _sampling_args(sampling) if sampling is not None else ["--temperature", str(gate.quality.temperature)]
    args += [
        "--prompts",
        str(prompts),
        "--concurrency",
        str(concurrency),
        "--max-tokens",
        str(gate.max_tokens),
        "--num-spec-tokens",
        str(handle.config.speculative.num_speculative_tokens if handle.config.speculative else 0),
        "--request-metrics",
        "detailed",
        "--responses-out",
        str(responses_path(out)),
        "--label",
        out.stem,
    ]
    if limit is not None:
        args += ["--limit", str(limit)]
    if multi_turn:
        args.append("--multi-turn")
    result = _bench(ctx, out.stem, "bench_spec.py", args, out)
    _archive(ctx, responses_path(out), "quality_responses")
    return result


def suite_multi_turn(ctx: RunContext) -> bool:
    """Whether the built evaluation suite evaluates every turn of its conversations (Spec-Bench's MT-bench rows)."""
    manifest = ctx.gate_dir / "gate_suite_manifest.json"
    return bool(manifest.is_file() and _read_json(manifest).get("multi_turn"))


def _prepare_suite(ctx: RunContext) -> None:
    """Fetch, build and verify the evaluation suite (``gate.suite``) in ``gate/<suite>/`` and GSM8K in ``gate/gsm8k/``."""
    if ctx.suite_ready:
        return
    gate_dir = ctx.gate_dir
    gate_mount = _same_path(gate_dir, read_only=False)
    suite = ctx.resolved.gate.suite
    eval_dir = _ensure_suite_files(ctx, suite)
    gate_dir.mkdir(parents=True, exist_ok=True)
    if not (gate_dir / "gate_suite_manifest.json").is_file():
        _job(
            ctx,
            "tool-gatebuild",
            "gate_suite.py",
            ["build", "--suite", suite, "--eval-dir", str(eval_dir), "--out-dir", str(gate_dir)],
            mounts=[gate_mount, _same_path(eval_dir)],
        )
    _job(ctx, "tool-gateverify", "gate_suite.py", ["verify", "--gate-dir", str(gate_dir)], mounts=[gate_mount])
    gsm8k_dir = ctx.resolved.paths.gsm8k_dir
    if not (gsm8k_dir / "gsm8k_test.jsonl").is_file():
        gsm8k_dir.mkdir(parents=True, exist_ok=True)
        _job(
            ctx,
            "tool-gsm8kfetch",
            "gsm8k_eval.py",
            ["fetch", "--out-dir", str(gsm8k_dir)],
            mounts=[_same_path(gsm8k_dir, read_only=False)],
            image=ctx.train_image,  # needs pyarrow
            network="host",
        )
    ctx.suite_ready = True


# --------------------------------------------------------------------------- phase: controls

#: TorchSpec iteration directory of the step-0 control checkpoints (controls.py).
CONTROL_ITERATION = "iter_0000001"
#: T=0 sampling of the calibration windows (bench_spec's gate defaults, sent explicitly).
_GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}


def _suite_step(ctx: RunContext, name: str) -> str:
    """A control step that measures on the evaluation suite's prompts runs in ``controls/<suite>/<name>/``."""
    return f"{ctx.resolved.gate.suite}/{name}"


def controls_report_path(ctx: RunContext) -> Path:
    """One controls report per evaluation suite (its suite-independent steps are shared)."""
    return ctx.resolved.paths.controls_dir / ctx.resolved.gate.suite / "controls_report.json"


def controls_failure_path(ctx: RunContext) -> Path:
    """Where a failed rerun of the controls is recorded while an earlier passed report is kept."""
    return ctx.resolved.paths.controls_dir / ctx.resolved.gate.suite / "controls_report.failed.json"


def load_controls_report(ctx: RunContext, *, ignore_failure: bool = False) -> dict[str, Any] | None:
    """The controls report; a passed one must still match its sha256.

    A failed rerun goes to :func:`controls_failure_path` and blocks callers until a rerun passes; only the controls phase passes ``ignore_failure``."""
    path = controls_report_path(ctx)
    failure = controls_failure_path(ctx)
    if failure.is_file() and not ignore_failure:
        recorded = _read_json(failure).get("error")
        raise OrchestratorError(
            f"the latest controls run failed ({recorded}); its report is {failure}, and the earlier passed report "
            f"{path} is kept unchanged. Rerun execution.phases=controls (steps that passed are reused) before "
            "anything that needs passed controls"
        )
    if not path.is_file():
        return None
    report = _read_json(path)
    if report.get("schema") != CONTROLS_SCHEMA or report.get("method") != ctx.method:
        raise OrchestratorError(f"{path} is not a {ctx.method} {CONTROLS_SCHEMA} report")
    sha = file_sha256(path)
    if report.get("status") in CONTROL_PASSED:
        sidecar = path.with_suffix(".sha256")
        recorded = sidecar.read_text(encoding="utf-8").split()[0] if sidecar.is_file() else None
        if recorded != sha:
            raise OrchestratorError(
                f"{path} changed after the controls passed (sha256 {sha} != {recorded}); restore it, or delete the "
                "controls directory and rerun the controls phase"
            )
    return {**report, "sha256": sha}


def _evidence_path(ctx: RunContext) -> Path | None:
    value = (ctx.resolved.recipe().get("execution") or {}).get("serving_backends_evidence")
    return Path(str(value)).expanduser() if value not in (None, "") else None


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _control_step(
    ctx: RunContext, name: str, inputs: Mapping[str, Any], run_step: Callable[[Path], dict[str, Any]]
) -> dict[str, Any]:
    """Run one control in ``controls/<name>/`` unless it already passed with the same inputs.

    A non-passing or changed step is moved aside to ``<name>.stale-<utc>`` and redone."""
    step_dir = ctx.resolved.paths.controls_dir / name
    result_path = step_dir / "result.json"
    wanted = _jsonable(inputs)
    if result_path.is_file():
        previous = _read_json(result_path)
        if previous.get("status") in CONTROL_PASSED and previous.get("inputs") == wanted:
            logger.info("controls: %s already %s; reusing it", name, previous["status"])
            return previous
    ctx.controls_rerun.append(name)
    if not ctx.controls_preflight:
        # Disk gate and a GPU fail-fast only when a control actually runs (a reused one writes nothing).
        _disk(ctx, "controls")
        select_eval_gpu(ctx, "controls")
        ctx.controls_preflight = True
    if step_dir.exists():
        stale = _move_aside(step_dir)
        logger.warning("controls: %s did not pass for these inputs; kept that attempt as %s", name, stale.name)
    step_dir.mkdir(parents=True)
    started = utc_timestamp()
    try:
        outcome = run_step(step_dir)
    except Exception as error:
        _write_json(
            result_path,
            {
                "step": name,
                "inputs": wanted,
                "status": "fail",
                "problems": [f"{type(error).__name__}: {error}"],
                "started_utc": started,
                "finished_utc": utc_timestamp(),
            },
        )
        raise
    result = {**outcome, "step": name, "inputs": wanted, "started_utc": started, "finished_utc": utc_timestamp()}
    _write_json(result_path, result)
    logger.info("controls: %s %s", name, result.get("status"))
    return result


def _controls_relative(ctx: RunContext, path: Path) -> str:
    return str(Path(path).resolve().relative_to(ctx.resolved.paths.controls_dir.resolve()))


def _dev_parquet(ctx: RunContext) -> Path:
    """The frozen dev set (``data/final``), checked against its recorded sha256."""
    final = _data_dirs(ctx)["final"]
    manifest_path = final / "data_manifest.json"
    if not manifest_path.is_file():
        raise OrchestratorError(
            f"the forward-only control evaluates on the frozen dev set, but {manifest_path} is missing; run the data "
            "phase before the controls"
        )
    manifest = _read_json(manifest_path)
    dev = manifest.get("dev_file") or {}
    path = final / str(dev.get("file") or "")
    if manifest.get("status") != "ok" or not dev.get("file") or not path.is_file():
        raise OrchestratorError(f"{manifest_path} records no usable dev parquet; rerun the data phase")
    if dev.get("sha256") and file_sha256(path) != dev["sha256"]:
        raise OrchestratorError(f"{path} no longer matches the sha256 recorded in {manifest_path}")
    return path


def _control_draft_config(ctx: RunContext, step_dir: Path) -> tuple[Path, str]:
    """The TorchSpec draft JSON a stage of this recipe would train (written into the step)."""
    path = step_dir / "draft_config.json"
    return path, geometry.write_draft_config(path, ctx.resolved.target.draft_config(ctx.resolved.algorithm, ctx.method))


def _export_entry(ctx: RunContext, export: ExportArtifacts) -> dict[str, Any]:
    return {
        "dir": _controls_relative(ctx, export.export_dir),
        "content_sha256": export.content_sha256,
        "validation": _controls_relative(ctx, export.validation_report),
    }


def _control_server_config(
    ctx: RunContext,
    port: int,
    *,
    draft_mount: str,
    backends: Mapping[str, Any],
    mode: str = "timing",
    eager: bool = False,
    num_speculative_tokens: int | None = None,
    vllm_method: str | None = None,
) -> ServerConfig:
    config = _server_config(
        ctx,
        "ctrl",
        port,
        arm="spec",
        mode=mode,
        draft_mount=draft_mount,
        backends=backends,
        num_speculative_tokens=num_speculative_tokens,
        vllm_method=vllm_method,
    )
    return dataclasses.replace(config, eager=eager)


#: vLLM start-up lines that show whether CUDA graphs were captured: ``cudagraph_mode`` in the engine config,
#: ``Capturing CUDA graphs`` for the target and ``Capturing model for ...`` for the draft;
#: an eager server logs ``Cudagraph is disabled under eager mode`` instead.
_CUDAGRAPH_MODE_RE = re.compile(r"'cudagraph_mode': <CUDAGraphMode\.([A-Z_]+)")
_ENFORCE_EAGER_RE = re.compile(r"\benforce_eager=(True|False)\b")
_TARGET_CAPTURE_RE = re.compile(r"Capturing CUDA graphs \(([A-Z_]+)\)")
_DRAFT_SPECULATOR_RE = re.compile(r"Capturing model for (\S+) speculator")
_DRAFT_CAPTURE_RE = re.compile(r"Capturing (\w+) CUDA graphs \(([A-Z_]+)\)")
GRAPH_CAPTURE_FINISHED = "Graph capturing finished in"
EAGER_CUDAGRAPH_DISABLED = "Cudagraph is disabled under eager mode"


def graph_capture_evidence(log_text: str) -> dict[str, Any]:
    """What a vLLM server log shows about CUDA graphs (see the start-up lines above)."""
    modes = _CUDAGRAPH_MODE_RE.findall(log_text)
    eager = _ENFORCE_EAGER_RE.findall(log_text)
    return {
        "cudagraph_mode": modes[-1] if modes else None,
        "enforce_eager": None if not eager else eager[-1] == "True",
        "target_captures": sorted(set(_TARGET_CAPTURE_RE.findall(log_text))),
        "draft_speculators": sorted(set(_DRAFT_SPECULATOR_RE.findall(log_text))),
        "draft_captures": sorted({f"{name}:{mode}" for name, mode in _DRAFT_CAPTURE_RE.findall(log_text)}),
        "captures_finished": log_text.count(GRAPH_CAPTURE_FINISHED),
        "eager_marker": EAGER_CUDAGRAPH_DISABLED in log_text,
    }


def graph_capture_problems(evidence: Mapping[str, Any], *, eager: bool, speculative: bool = True) -> list[str]:
    """Why a server log does not prove its mode: eager must capture nothing, graph must capture target and draft.

    A graph server must positively show ``cudagraph_mode`` other than ``NONE`` and finished captures."""
    captured = list(evidence.get("target_captures") or []) + list(evidence.get("draft_speculators") or [])
    captured += list(evidence.get("draft_captures") or [])
    mode = evidence.get("cudagraph_mode")
    problems: list[str] = []
    if eager:
        if evidence.get("enforce_eager") is not True:
            problems.append(f"the engine config shows enforce_eager={evidence.get('enforce_eager')}, not True")
        if not (mode == "NONE" or (mode is None and evidence.get("eager_marker"))):
            problems.append(f"the engine config shows cudagraph_mode {mode}, not NONE")
        if captured or evidence.get("captures_finished"):
            problems.append(f"an eager server captured CUDA graphs ({captured})")
        return problems
    if evidence.get("enforce_eager") is not False:
        problems.append(f"the engine config shows enforce_eager={evidence.get('enforce_eager')}, not False")
    if mode in (None, "NONE"):
        problems.append(f"the engine config shows cudagraph_mode {mode}: no CUDA graphs")
    if not evidence.get("target_captures"):
        problems.append("no 'Capturing CUDA graphs (...)' line: the target captured no CUDA graph")
    if speculative and not (evidence.get("draft_speculators") or evidence.get("draft_captures")):
        problems.append("no 'Capturing model for ... speculator' line: the draft captured no CUDA graph")
    if not evidence.get("captures_finished"):
        problems.append(f"no {GRAPH_CAPTURE_FINISHED!r} line")
    return problems


def _probe(ctx: RunContext, handle: ServerHandle, label: str, out: Path) -> dict[str, Any]:
    """``controls.py probe-request`` against a running server, plus its log checks (:func:`graph_capture_evidence`).

    ``result`` is relative to ``controls/``."""
    k = handle.config.speculative.num_speculative_tokens if handle.config.speculative else 0
    result, ok = _bench(
        ctx,
        label,
        "controls.py",
        ["probe-request", *_server_args(handle), "--num-spec-tokens", str(k), "--label", label],
        out,
    )
    log = ctx.runtime.server_log(handle)
    problems = [str(problem) for problem in result.get("problems") or []]
    problems += serving.check_server_log(handle, log)
    return {
        "status": "pass" if ok and not problems else "fail",
        "problems": problems,
        "eager": handle.config.eager,
        "attention_backend": handle.config.attention_backend,
        "num_speculative_tokens": k,
        "al": result.get("al"),
        "completion_tokens": result.get("completion_tokens"),
        "graph_capture": graph_capture_evidence(log),
        "result": _controls_relative(ctx, out),
    }


def _serve_probes(
    ctx: RunContext,
    label: str,
    draft_dir: Path,
    out_dir: Path,
    *,
    backends: Mapping[str, Any],
    modes: Sequence[str] = ("eager", "graph"),
    num_speculative_tokens: int | None = None,
    vllm_method: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load-only plus single-request probes of a draft: eager first, then graph."""
    log_dir = ctx.run_dir / "logs" / "servers"
    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        select_eval_gpu(ctx, f"{label}-{mode}")
        port = ctx.runtime.allocate_ports(1)[0]
        config = _control_server_config(
            ctx,
            port,
            draft_mount=str(Path(draft_dir).resolve()),
            backends=backends,
            eager=mode == "eager",
            num_speculative_tokens=num_speculative_tokens,
            vllm_method=vllm_method,
        )
        try:
            handle = _start_server(ctx, config, draft_dir=draft_dir, log_dir=log_dir)
        except (ServerStartupError, OrchestratorError) as error:
            results[mode] = {"status": "fail", "problems": [f"the server did not start: {str(error)[:2000]}"]}
            break  # graph mode after a failed eager load proves nothing more
        try:
            results[mode] = _probe(ctx, handle, f"{label}-{mode}", out_dir / f"probe_{mode}.json")
        finally:
            _stop(ctx, [handle], log_dir, suffix=f"-{label}-{mode}")
        if results[mode]["status"] != "pass":
            break
    return results


def _probes_problems(probes: Mapping[str, Mapping[str, Any]], modes: Sequence[str]) -> list[str]:
    problems = [f"{mode}: {problem}" for mode, probe in probes.items() for problem in probe.get("problems") or []]
    problems += [f"{mode}: not run" for mode in modes if mode not in probes]
    return problems


def _measure_control_al(
    ctx: RunContext,
    label: str,
    draft_dir: Path,
    step_dir: Path,
    backends: Mapping[str, Any],
) -> dict[str, Any]:
    """Graph-mode diagnostic server of a K=7 control: a single-request probe, then its AL on the control subset."""
    log_dir = ctx.run_dir / "logs" / "servers"
    select_eval_gpu(ctx, f"{label}-graph")
    port = ctx.runtime.allocate_ports(1)[0]
    config = _control_server_config(
        ctx, port, draft_mount=str(Path(draft_dir).resolve()), backends=backends, mode="diagnostic"
    )
    handle = _start_server(ctx, config, draft_dir=draft_dir, log_dir=log_dir)
    measured: dict[str, Any] = {"files": {}}
    try:
        measured["probe"] = _probe(ctx, handle, f"{label}-graph", step_dir / "probe_graph.json")
        problems = list(measured["probe"]["problems"])
        if measured["probe"]["status"] == "pass":
            for key, prompts in (("al_reference", "control_subset.jsonl"),):
                out = step_dir / f"{key}.json"
                result, ok = _quality(ctx, handle, ctx.gate_dir / prompts, out, concurrency=QUALITY_CONCURRENCY)
                measured[key] = (result.get("macro") or {}).get("al")
                path = _controls_relative(ctx, out)
                measured["files"][key] = {"path": path, "sha256": file_sha256(out)}
                if not ok or measured[key] is None:
                    problems += [f"{key}: {v}" for v in result.get("violations") or ["no valid macro AL"]][:10]
    finally:
        _stop(ctx, [handle], log_dir, suffix=f"-{label}-graph")
    measured["problems"] = problems
    return measured


def _step_untrained_export(ctx: RunContext, step_dir: Path) -> dict[str, Any]:
    """(d) init-only weights of a fresh cold-start draft -> real export -> strict validation."""
    draft_path, draft_sha = _control_draft_config(ctx, step_dir)
    init_root = step_dir / "init"
    init, ok = _bench(
        ctx,
        "ctrl-untrained-init",
        "controls.py",
        [
            "init-checkpoint",
            "--method",
            ctx.method,
            "--config",
            str(draft_path),
            "--target-model-path",
            ctx.model_mount,
            "--embedding-key",
            ctx.resolved.model.embedding_key,
            "--seed",
            str(UNTRAINED_PROBE_SEED),
            "--torchspec-dir",
            str(ctx.torchspec_dir.resolve()),
            "--output",
            str(init_root),
        ],
        step_dir / "init_result.json",
        network="none",
        image=ctx.train_image,
        mounts=[_same_path(ctx.model_dir), _same_path(ctx.torchspec_dir)],
        pythonpath=(str(ctx.torchspec_dir.resolve()),),
    )
    if not ok:
        return {"status": "fail", "problems": [f"init-only weights: {p}" for p in init.get("problems") or ["failed"]]}
    export = _export_and_validate(
        ctx,
        label="ctrl-untrained",
        roles=("tool-ctrlexport", "tool-ctrlvalidate"),
        checkpoint=init_root / CONTROL_ITERATION,
        draft_config=draft_path,
        exports_root=step_dir / "exports",
        work=step_dir,
        aux_layers=ctx.resolved.target_layer_ids,
    )
    return {
        "status": "pass",
        "problems": [],
        "draft_config_sha256": draft_sha,
        "init": {key: init.get(key) for key in ("tensors", "parameters", "seed")},
        "export": _export_entry(ctx, export),
    }


def position0_macro(quality: Mapping[str, Any]) -> float | None:
    """Task macro of the position-0 acceptance rate of a ``bench_spec.py quality`` output."""
    tasks = quality.get("tasks") or {}
    names = (quality.get("macro") or {}).get("tasks") or list(tasks)
    values = []
    for name in names:
        per_position = (tasks.get(name) or {}).get("per_position")
        if not per_position or not _finite_number(per_position[0]):
            return None
        values.append(float(per_position[0]))
    return sum(values) / len(values) if values else None


def _finite_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _step_untrained_probe(
    ctx: RunContext, step_dir: Path, export_dir: Path, backends: Mapping[str, Any]
) -> dict[str, Any]:
    """(d) the untrained export: load, one request (eager then graph), then the negative control.

    Its AL and position-0 acceptance on the control subset are the untrained baseline (reported, never gating)."""
    probes = _serve_probes(ctx, "ctrl-untrained", export_dir, step_dir, backends=backends, modes=("eager",))
    result: dict[str, Any] = {"export": _controls_relative(ctx, export_dir), "probes": probes}
    if probes.get("eager", {}).get("status") != "pass":
        return {**result, "status": "fail", "problems": _probes_problems(probes, ("eager", "graph"))}
    measured = _measure_control_al(ctx, "ctrl-untrained", export_dir, step_dir, backends)
    probes["graph"] = measured["probe"]
    problems = list(measured["problems"])
    negative: dict[str, Any] = {"al": measured.get("al_reference"), "files": measured["files"]}
    reference = step_dir / "al_reference.json"
    if reference.is_file():
        quality = _read_json(reference)
        negative["acc0"] = position0_macro(quality)
        negative["al_ci"] = ((quality.get("macro") or {}).get("bootstrap") or {}).get("macro_ci")
        negative["prompts_sha256"] = (quality.get("prompts") or {}).get("sha256")
    if not _positive(negative.get("al")) or not _finite_number(negative.get("acc0")):
        problems.append("the untrained export's control-subset AL and position-0 acceptance were not measured")
    return {**result, "status": "pass" if not problems else "fail", "problems": problems, "negative_control": negative}


def _step_gpu_gate(ctx: RunContext, step_dir: Path) -> dict[str, Any]:
    """The single-GPU hard gate (``gpu_gate.py``) of this recipe's draft in the training image.

    Checks block-mask forward/backward, gradients, one AdamW step and a falling loss at short and full length."""
    draft_path, draft_sha = _control_draft_config(ctx, step_dir)
    gpu = select_eval_gpu(ctx, "controls:gpu-gate")
    out = step_dir / "gpu_gate.json"
    lengths = sorted({GPU_GATE_SHORT_SEQ_LEN, ctx.resolved.data.max_seq_length})
    runner_dir = ctx.assets / "dflash_family" / "common"
    job = ContainerJob(
        role="ctrl-gpugate",
        image=ctx.train_image,
        command=(
            str(runner_dir.resolve() / "scripts" / "controls.py"),
            "gpu-gate",
            "--method",
            ctx.method,
            "--draft-config",
            str(draft_path),
            "--target",
            ctx.model_mount,
            "--embedding-key",
            ctx.resolved.model.embedding_key,
            "--norm-key",
            ctx.resolved.model.norm_key,
            "--lm-head-key",
            ctx.resolved.model.lm_head_key,
            "--regular-vocab",
            str(ctx.resolved.target.regular_vocab),
            "--learning-rate",
            str(ctx.resolved.training.learning_rate),
            "--seq-lens",
            ",".join(str(length) for length in lengths),
            "--steps",
            str(GPU_GATE_STEPS),
            "--out-dir",
            str(step_dir),
            "--kernel-cache",
            str(step_dir / "kernel-cache"),
            "--chown",
            f"{os.getuid()}:{os.getgid()}",
            "--sitecustomize-dir",
            str(runner_dir.resolve() / "python"),
            "--out",
            str(out),
        ),
        mounts=(
            _same_path(runner_dir),
            _same_path(step_dir, read_only=False),
            _same_path(ctx.model_dir),
            _same_path(ctx.torchspec_dir),
        ),
        pythonpath=(str(ctx.torchspec_dir.resolve()),),
        gpus=(gpu,),
        extra_args=GPU_JOB_DOCKER_ARGS,
        # Like the training container: the patches and TorchSpec run as root; controls.py hands the outputs back.
        run_as_user=False,
        timeout_s=GPU_GATE_TIMEOUT_S * len(lengths) + 900,
        log_path=ctx.run_dir / "logs" / "ctrl-gpugate.log",
    )
    result = ctx.runtime.run_job(ctx.identity, job)
    ctx.report["jobs"].append(
        {"role": job.role, "script": "controls.py", "args": ["gpu-gate"], "exit_code": result.exit_code}
    )
    if result.exit_code not in (0, 1) or not out.is_file():
        raise JobFailed(f"controls.py gpu-gate exited {result.exit_code}; see {result.log_path}")
    summary = _read_json(out)
    problems = [str(problem) for problem in summary.get("problems") or []]
    passed = result.exit_code == 0 and summary.get("status") == "pass" and not problems
    return {
        "status": "pass" if passed else "fail",
        "problems": problems or ([] if passed else ["the single-GPU hard gate did not pass"]),
        "draft_config_sha256": draft_sha,
        "seq_lens": lengths,
        "gpu": gpu,
        "runs": summary.get("runs"),
        "result": _controls_relative(ctx, out),
    }


def _calibration_candidate(
    ctx: RunContext, step_dir: Path, arm: str, backend: str, aiter: bool, spec_draft: Path
) -> dict[str, Any]:
    """Short speed windows (C1/C8/C32) of one target-backend candidate on a fresh timing-mode server."""
    tag = f"{arm}-{backend.lower().replace('_', '')}-aiter{int(aiter)}"
    log_dir = ctx.run_dir / "logs" / "servers"
    draft_mount = None if arm == "baseline" else str(Path(spec_draft).resolve())
    for attempt in range(1, WINDOW_ATTEMPTS + 1):
        entry: dict[str, Any] = {
            "arm": arm,
            "attention_backend": backend,
            "aiter": aiter,
            "legal": True,
            "reasons": [],
            "windows": {},
        }
        gpu = select_eval_gpu(ctx, f"cal-{tag}:before")
        port = ctx.runtime.allocate_ports(1)[0]
        config = _server_config(
            ctx,
            "base" if arm == "baseline" else "spec",
            port,
            arm=arm,
            mode="timing",
            draft_mount=draft_mount,
            backends={arm: {"attention_backend": backend, "aiter": aiter}},
        )
        try:
            handle = _start_server(ctx, config, draft_dir=None if arm == "baseline" else spec_draft, log_dir=log_dir)
        except (ServerStartupError, OrchestratorError) as error:
            entry["legal"] = False
            entry["reasons"].append(f"the server did not start: {str(error)[:500]}")
            return entry
        try:
            for level in CALIBRATION_CONCURRENCY:
                out = step_dir / f"{tag}-c{level}.json"
                result, ok = _bench(
                    ctx,
                    f"cal-{tag}-c{level}",
                    "bench_spec.py",
                    [
                        "speed-window",
                        *_server_args(handle),
                        *_sampling_args(_GREEDY),
                        "--prompts",
                        str(ctx.gate_dir / "speed_prompts.jsonl"),
                        "--limit",
                        str(CALIBRATION_PROMPTS[level]),
                        "--arm",
                        arm,
                        "--round",
                        "0",
                        "--concurrency",
                        str(level),
                        "--max-tokens",
                        str(CALIBRATION_MAX_TOKENS),
                        "--warmup",
                        str(2 * level),
                        "--num-spec-tokens",
                        str(ctx.resolved.num_speculative_tokens),
                        "--label",
                        f"cal-{tag}-c{level}",
                    ],
                    out,
                )
                valid = ok and result.get("valid") is not False
                entry["windows"][str(level)] = {
                    "throughput": result.get("throughput_tokens_per_second"),
                    "al": result.get("al"),
                    "median_tpot": result.get("median_tpot"),
                    "valid": valid,
                    "result": out.name,
                }
                if not valid:
                    entry["reasons"] += [f"C{level}: {v}" for v in result.get("violations") or ["invalid window"]][:5]
            entry["reasons"] += serving.check_server_log(handle, ctx.runtime.server_log(handle))
        finally:
            _stop(ctx, [handle], log_dir, suffix=f"-cal-{tag}-a{attempt}")
        after = ctx.runtime.gpu_check(ctx.identity, [gpu])
        ctx.report["gpu_checks"].append({"label": f"cal-{tag}:after", **after.to_dict()})
        if after.ok:
            entry["legal"] = not entry["reasons"]
            return entry
        logger.warning("calibration %s attempt %d discarded: external GPU load (%s)", tag, attempt, after.summary())
    raise OrchestratorError(
        f"runtime calibration of {tag}: external GPU load voided {WINDOW_ATTEMPTS} attempts; nothing was killed"
    )


def _step_calibration(ctx: RunContext, step_dir: Path, spec_draft: Path) -> dict[str, Any]:
    """Measure every target-backend candidate per arm and pick the fastest legal one."""
    candidates = [
        _calibration_candidate(ctx, step_dir, arm, backend, aiter, spec_draft)
        for arm in ("baseline", "spec")
        for backend in CALIBRATION_BACKENDS
        for aiter in CALIBRATION_AITER
    ]
    selection = select_backends(candidates)

    def chosen(arm: str) -> Mapping[str, Any]:
        choice = selection[arm]
        return next(
            c
            for c in selection["candidates"]
            if c["arm"] == arm
            and c["attention_backend"] == choice["attention_backend"]
            and bool(c["aiter"]) == choice["aiter"]
        )

    return {
        "status": "pass",
        "problems": [],
        "selected": {arm: selection[arm] for arm in ("baseline", "spec")},
        "candidates": selection["candidates"],
        "runtime_curve": runtime_curve(chosen("baseline"), chosen("spec")),
        "spec_draft": _controls_relative(ctx, spec_draft),
        "gpu": ctx.eval_gpu,
        "image_id": ctx.base_image,
        "windows": {
            "prompts": {str(level): CALIBRATION_PROMPTS[level] for level in CALIBRATION_CONCURRENCY},
            "max_tokens": CALIBRATION_MAX_TOKENS,
            "sampling": dict(_GREEDY),
        },
    }


def _calibrate_backends(ctx: RunContext, spec_draft: Path) -> dict[str, Any]:
    """Write (or reuse) ``gate/serving_backends.json``; returns the calibration summary.

    Precedence: frozen Gate Spec, imported evidence, an existing file, then a measurement."""
    path = ctx.gate_dir / "serving_backends.json"
    evidence = _evidence_path(ctx)
    frozen = _frozen_gate(ctx)
    if frozen is not None:
        if evidence is not None:
            logger.warning("controls: the Gate Spec is frozen; ignoring %s (its backends never change)", evidence.name)
        target = (frozen.spec.get("serving") or {}).get("target_backends") or {}
        return {"status": "pass", "source": "frozen_gate_spec", "backends": dict(target)}
    if evidence is not None:
        document = import_backends_evidence(evidence, ctx.method)
        current = _read_json(path) if path.is_file() else {}
        same = (
            current.get("source") == "imported"
            and (current.get("provenance") or {}).get("evidence_sha256") == document["provenance"]["evidence_sha256"]
        )
        if not same:
            if path.is_file():
                logger.warning("controls: replacing %s with the imported calibration %s", path, evidence.name)
            _write_json(path, document)
        backends = serving_backends(ctx.gate_dir)
        return {"status": "pass", "source": "imported", "backends": backends}
    if path.is_file():
        backends = serving_backends(ctx.gate_dir)
        return {"status": "pass", "source": backends["source"], "reused": True, "backends": backends}
    inputs = {
        "image": ctx.base_image,
        "spec_draft": _controls_relative(ctx, spec_draft),
        "candidates": [list(CALIBRATION_BACKENDS), list(CALIBRATION_AITER)],
        "prompts": {str(level): CALIBRATION_PROMPTS[level] for level in CALIBRATION_CONCURRENCY},
        "max_tokens": CALIBRATION_MAX_TOKENS,
    }
    measured = _control_step(
        ctx, _suite_step(ctx, "calibration"), inputs, lambda step: _step_calibration(ctx, step, spec_draft)
    )
    result_path = ctx.resolved.paths.controls_dir / _suite_step(ctx, "calibration") / "result.json"
    selected = measured["selected"]
    _write_json(
        path,
        {
            "schema": SERVING_BACKENDS_SCHEMA,
            "method": ctx.method,
            "source": "measured",
            "baseline": {key: selected["baseline"][key] for key in ("attention_backend", "aiter")},
            "spec": {
                **{key: selected["spec"][key] for key in ("attention_backend", "aiter")},
                "draft_attention_backend": serving.DRAFT_ATTENTION_BACKEND,
            },
            "provenance": {
                "rule": (
                    "fastest legal candidate per arm: geometric mean over C1/C8/C32 of throughput / best; ties within "
                    f"{CALIBRATION_TIE_FRACTION:.0%} prefer aiter off, then the higher score; a speculative candidate below "
                    f"{CALIBRATION_MIN_AL_FRACTION} x the best AL is not legal"
                ),
                "measured_utc": measured.get("finished_utc"),
                "run_id": ctx.identity.run_id,
                "gpu": measured.get("gpu"),
                "spec_draft": measured.get("spec_draft"),
                "candidates_file": _relative(result_path, ctx.resolved.paths.run_root),
                "candidates_sha256": file_sha256(result_path),
                "selected": selected,
                "runtime_curve": measured.get("runtime_curve"),
            },
        },
    )
    backends = serving_backends(ctx.gate_dir)
    return {"status": "pass", "source": "measured", "backends": backends, "runtime_curve": measured["runtime_curve"]}


def _step_official_direct(ctx: RunContext, step_dir: Path, backends: Mapping[str, Any]) -> dict[str, Any]:
    """(a) the official DSpark draft served directly: eager probe, graph probe, then AL_official."""
    control_dir = _ensure_official_control(ctx)
    probes = _serve_probes(ctx, "ctrl-official", control_dir, step_dir, backends=backends, modes=("eager",))
    repo, revision = _require_public_control(ctx)
    result: dict[str, Any] = {
        "control": {
            "repo": repo,
            "revision": revision,
            "dir": _controls_relative(ctx, control_dir),
        },
        "probes": probes,
    }
    if probes.get("eager", {}).get("status") != "pass":
        return {**result, "status": "fail", "problems": _probes_problems(probes, ("eager",))}
    measured = _measure_control_al(ctx, "ctrl-official", control_dir, step_dir, backends)
    probes["graph"] = measured["probe"]
    problems = list(measured["problems"])
    return {
        **result,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "al_reference": measured.get("al_reference"),
        "files": measured["files"],
    }


def _step_roundtrip(
    ctx: RunContext, step_dir: Path, backends: Mapping[str, Any], reference_al: float
) -> dict[str, Any]:
    """(b) official DSpark ``HF -> TorchSpec -> HF``: our exporter, bitwise weights, served AL equality."""
    control_dir = _ensure_official_control(ctx)
    draft_path, draft_sha = _control_draft_config(ctx, step_dir)
    load_root = step_dir / "torchspec"
    imported, ok = _bench(
        ctx,
        "ctrl-roundtrip-import",
        "controls.py",
        [
            "torchspec-import",
            "--input",
            str(control_dir),
            "--config",
            str(draft_path),
            "--output",
            str(load_root),
            "--torchspec-dir",
            str(ctx.torchspec_dir.resolve()),
            "--log",
            str(step_dir / "convert_to_torchspec.log"),
        ],
        step_dir / "import_result.json",
        network="none",
        image=ctx.train_image,
        mounts=[_same_path(control_dir), _same_path(ctx.torchspec_dir)],
        pythonpath=(str(ctx.torchspec_dir.resolve()),),
    )
    result: dict[str, Any] = {
        "draft_config_sha256": draft_sha,
        "import": {key: imported.get(key) for key in ("matched", "model_keys", "fresh_init", "ignored", "problems")},
    }
    if not ok:
        return {
            **result,
            "status": "fail",
            "problems": [f"HF -> TorchSpec: {p}" for p in imported.get("problems") or []],
        }
    export = _export_and_validate(
        ctx,
        label="ctrl-roundtrip",
        roles=("tool-ctrlexport", "tool-ctrlvalidate"),
        checkpoint=load_root / CONTROL_ITERATION,
        draft_config=draft_path,
        exports_root=step_dir / "exports",
        work=step_dir,
        aux_layers=ctx.resolved.target_layer_ids,
    )
    result["export"] = _export_entry(ctx, export)
    compared, same = _bench(
        ctx,
        "ctrl-roundtrip-compare",
        "controls.py",
        ["compare-weights", "--reference", str(control_dir), "--candidate", str(export.export_dir)],
        step_dir / "weights_compare.json",
        network="none",
        mounts=[_same_path(control_dir)],
    )
    result["weights"] = {key: compared.get(key) for key in ("compared", "equal", "dropped", "different")}
    if not same:
        return {**result, "status": "fail", "problems": [f"weights: {p}" for p in compared.get("problems") or []]}
    probes = _serve_probes(ctx, "ctrl-roundtrip", export.export_dir, step_dir, backends=backends, modes=("eager",))
    result["probes"] = probes
    if probes.get("eager", {}).get("status") != "pass":
        return {**result, "status": "fail", "problems": _probes_problems(probes, ("eager",))}
    measured = _measure_control_al(ctx, "ctrl-roundtrip", export.export_dir, step_dir, backends)
    probes["graph"] = measured["probe"]
    problems = list(measured["problems"])
    al = measured.get("al_reference")
    difference = (float(al) / reference_al - 1.0) if _positive(al) and reference_al > 0 else None
    if difference is None:
        problems.append("no served AL for the round-tripped draft")
    elif abs(difference) > ROUNDTRIP_AL_TOLERANCE:
        problems.append(
            f"served AL {al:.4f} differs from the direct control's {reference_al:.4f} by {difference:+.2%} "
            f"(tolerance {ROUNDTRIP_AL_TOLERANCE:.0%})"
        )
    return {
        **result,
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "al_reference": al,
        "al_direct_reference": reference_al,
        "al_relative_difference": difference,
        "tolerance": ROUNDTRIP_AL_TOLERANCE,
        "files": measured["files"],
    }


def _step_forward_eval(ctx: RunContext, step_dir: Path, export_dir: Path, served_al: float) -> dict[str, Any]:
    """(c) TorchSpec forward-only eval of the round-tripped official weights on the frozen dev set."""
    dev = _dev_parquet(ctx)
    draft_path, draft_sha = _control_draft_config(ctx, step_dir)
    paths = train_config.LaunchPaths(
        target_model_path=ctx.model_mount,
        draft_model_config=str(draft_path),
        train_data_path=str(dev),
        eval_data_path=str(dev),
        output_dir=str(step_dir / "train"),
        wandb_dir=str(step_dir / "wandb"),
        cache_dir=str(step_dir / "torchspec_cache"),
        load_path=None,
    )
    rendered = train_config.render(
        ctx.resolved,
        paths=paths,
        seed=ctx.resolved.training.seed,
        draft_config=_read_json(draft_path),
        weight_map=geometry.load_weight_map(ctx.model_dir),
        save_interval=1,
        wandb_group=f"qsd-{ctx.method}-controls",
    )
    config_path = step_dir / "torchspec_forward_eval.yaml"
    config_sha = train_config.write_yaml(
        forward_eval_config(rendered, initial_draft=export_dir / "model.safetensors"), config_path
    )
    gpus = NODE_GPUS[: ctx.resolved.topology.world_size]
    _require_gpus(ctx, "controls:forward-eval", gpus)
    out = step_dir / "forward_eval.json"
    runner_dir = ctx.assets / "dflash_family" / "common"
    job = ContainerJob(
        role="ctrl-fwdeval",
        image=ctx.train_image,
        command=(
            str(runner_dir.resolve() / "scripts" / "controls.py"),
            "forward-eval",
            "--config",
            str(config_path),
            "--output-dir",
            str(step_dir / "train"),
            "--checkpoints-dir",
            str(step_dir / "train" / "checkpoints"),
            "--metrics-jsonl",
            str(step_dir / "metrics.jsonl"),
            "--events-jsonl",
            str(step_dir / "events.jsonl"),
            "--log",
            str(step_dir / "logs" / "forward_eval.log"),
            "--kernel-cache",
            str(step_dir / "kernel-cache"),
            "--ray-cpus",
            str(min(FORWARD_EVAL_RAY_CPUS, os.cpu_count() or FORWARD_EVAL_RAY_CPUS)),
            "--timeout",
            str(FORWARD_EVAL_TIMEOUT_S),
            "--chown",
            f"{os.getuid()}:{os.getgid()}",
            "--chown-root",
            str(step_dir),
            "--sitecustomize-dir",
            str(runner_dir.resolve() / "python"),
            "--out",
            str(out),
        ),
        mounts=(
            _same_path(runner_dir),
            _same_path(step_dir, read_only=False),
            _same_path(export_dir),
            _same_path(dev.parent),
            _same_path(ctx.model_dir),
            _same_path(ctx.torchspec_dir),
        ),
        pythonpath=(str(ctx.torchspec_dir.resolve()),),
        network="host",
        gpus=tuple(gpus),
        extra_args=GPU_JOB_DOCKER_ARGS,
        # TorchSpec runs as root, like the training container; controls.py hands the outputs back.
        run_as_user=False,
        timeout_s=FORWARD_EVAL_TIMEOUT_S + 900,
        log_path=ctx.run_dir / "logs" / "ctrl-fwdeval.log",
    )
    result = ctx.runtime.run_job(ctx.identity, job)
    ctx.report["jobs"].append(
        {"role": job.role, "script": "controls.py", "args": ["forward-eval"], "exit_code": result.exit_code}
    )
    if result.exit_code not in (0, 1) or not out.is_file():
        raise JobFailed(f"controls.py forward-eval exited {result.exit_code}; see {result.log_path}")
    verdict = forward_eval_verdict(_read_json(out), served_al)
    return {
        **verdict,
        "config_sha256": config_sha,
        "draft_config_sha256": draft_sha,
        "initial_draft": _controls_relative(ctx, export_dir / "model.safetensors"),
        "dev_parquet": _relative(dev, ctx.resolved.paths.run_root),
        "gpus": list(gpus),
        "learning_rate": FORWARD_EVAL_LR,
        "result": _controls_relative(ctx, out),
    }


def _step_community(ctx: RunContext, step_dir: Path, backends: Mapping[str, Any]) -> dict[str, Any]:
    """(e) the community DFlash2 draft: load/serve sanity at its native K only (eager, then graph)."""
    control = community_control(ctx)
    assert control is not None
    control_dir = _fetch_snapshot(ctx, control, community_control_dir(ctx), "community_control")
    native = native_speculative_tokens(_read_json(control_dir / "config.json"))
    probes = _serve_probes(
        ctx,
        "ctrl-community",
        control_dir,
        step_dir,
        backends=backends,
        num_speculative_tokens=native,
        vllm_method=serving.SERVING_METHOD["dflash2"],
    )
    problems = _probes_problems(probes, ("eager", "graph"))
    return {
        "status": "pass" if not problems else "fail",
        "problems": problems,
        "control": {
            "repo": control[0],
            "revision": control[1],
            "dir": _controls_relative(ctx, control_dir),
        },
        "native_num_speculative_tokens": native,
        "probes": probes,
        "scope": "format and serving sanity at the native K only; never an AL, data or recipe reference for K=7",
    }


def _require_passed(step: Mapping[str, Any], name: str) -> None:
    if step.get("status") not in CONTROL_PASSED:
        problems = "; ".join(str(p) for p in step.get("problems") or [])[:2000]
        raise OrchestratorError(f"control {name} failed: {problems or 'see its result.json'}")


#: Large per-step fields kept only in ``controls/<step>/result.json``.
_STEP_DETAIL_KEYS = frozenset({"candidates", "inputs"})


def _write_controls_report(
    ctx: RunContext,
    steps: Mapping[str, Mapping[str, Any]],
    backends: Mapping[str, Any] | None,
    error: str | None,
    *,
    keep_passed: bool = False,
) -> dict[str, Any]:
    """Write the controls report; with ``keep_passed``, a failure goes to its own file.

    The passed report, its sidecar and the sha256 recorded by the Gate Spec stay unchanged; a pass removes the failure file."""
    statuses = [str(step.get("status")) for step in steps.values()]
    if error is not None or any(status not in CONTROL_PASSED for status in statuses):
        status = "fail"
    else:
        status = "warn" if "warn" in statuses else "pass"
    control = public_control(ctx)
    community = community_control(ctx)
    control_pins: dict[str, Any] = {}
    if ctx.method == "dspark":
        control_pins["official_dspark_control"] = None if control is None else list(control)
    elif community is not None:
        control_pins["community_dflash2_control"] = list(community)
    report = {
        "schema": CONTROLS_SCHEMA,
        "method": ctx.method,
        "status": status,
        "error": error,
        "run_id": ctx.identity.run_id,
        "created_utc": utc_timestamp(),
        "pins": {
            **control_pins,
            "torchspec_commit": pins.TORCHSPEC_COMMIT,
            "vllm_base_digest": pins.VLLM_BASE_DIGEST,
        },
        "serving_backends": dict(backends) if backends is not None else None,
        # Run order (the JSON writer sorts mapping keys).
        "step_order": list(steps),
        "steps": {
            name: {key: value for key, value in step.items() if key not in _STEP_DETAIL_KEYS}
            for name, step in steps.items()
        },
    }
    path = controls_report_path(ctx)
    failure = controls_failure_path(ctx)
    if status not in CONTROL_PASSED and keep_passed:
        return {**report, "sha256": _write_json(failure, report)}
    sha = _write_json(path, report)
    sidecar = path.with_suffix(".sha256")
    if status in CONTROL_PASSED:
        sidecar.write_text(f"{sha}  {path.name}\n", encoding="utf-8")
        failure.unlink(missing_ok=True)
    elif sidecar.exists():
        sidecar.unlink()
    return {**report, "sha256": sha}


def _sitecustomize_sha256(ctx: RunContext) -> str:
    return file_sha256(ctx.assets / "dflash_family" / "common" / "python" / "sitecustomize.py")


def _recipe_inputs(ctx: RunContext) -> dict[str, Any]:
    """Inputs every draft-dependent control step is keyed by (re-run when any of them changes)."""
    return {
        "method": ctx.method,
        "draft_identity_sha256": ctx.resolved.draft_identity_sha256,
        "torchspec_commit": pins.TORCHSPEC_COMMIT,
        "image": ctx.train_image,
    }


def _phase_controls(ctx: RunContext) -> None:
    """Pre-training controls under ``controls/``, frozen once every control passed.

    Steps are keyed by their inputs and a passed step is reused; the first failure stops the phase after writing the report."""
    existing = load_controls_report(ctx, ignore_failure=True)
    control = public_control(ctx)
    if control is not None:
        _dev_parquet(ctx)  # the forward-only eval needs the frozen dev set: fail before any GPU work
    _prepare_suite(ctx)
    controls_dir = ctx.resolved.paths.controls_dir
    steps: dict[str, dict[str, Any]] = {}
    backends: dict[str, Any] | None = None
    error: str | None = None
    try:
        steps["untrained_export"] = _control_step(
            ctx,
            "untrained_export",
            {**_recipe_inputs(ctx), "seed": UNTRAINED_PROBE_SEED},
            lambda step: _step_untrained_export(ctx, step),
        )
        _require_passed(steps["untrained_export"], "untrained_export")
        steps["gpu_gate"] = _control_step(
            ctx,
            "gpu_gate",
            {
                **_recipe_inputs(ctx),
                "draft_config_sha256": steps["untrained_export"]["draft_config_sha256"],
                "sitecustomize_sha256": _sitecustomize_sha256(ctx),
                "seq_lens": sorted({GPU_GATE_SHORT_SEQ_LEN, ctx.resolved.data.max_seq_length}),
                "steps": GPU_GATE_STEPS,
                "learning_rate": ctx.resolved.training.learning_rate,
            },
            lambda step: _step_gpu_gate(ctx, step),
        )
        _require_passed(steps["gpu_gate"], "gpu_gate")
        untrained_dir = controls_dir / steps["untrained_export"]["export"]["dir"]
        # The official draft gives a realistic AL; without one the untrained K=7 export calibrates.
        spec_draft = untrained_dir if control is None else _ensure_official_control(ctx)
        calibration = _calibrate_backends(ctx, spec_draft)
        backends = dict(calibration["backends"])
        steps["calibration"] = {key: value for key, value in calibration.items() if key != "backends"}
        steps["calibration"]["backends"] = {arm: backends.get(arm) for arm in ("baseline", "spec")}
        serve_inputs = {"backends": _jsonable(backends), "image": ctx.base_image}
        steps["untrained_probe"] = _control_step(
            ctx,
            _suite_step(ctx, "untrained_probe"),
            {**serve_inputs, "export": steps["untrained_export"]["export"]["content_sha256"]},
            lambda step: _step_untrained_probe(ctx, step, untrained_dir, backends or {}),
        )
        _require_passed(steps["untrained_probe"], "untrained_probe")
        if control is not None:
            steps["official_direct"] = _control_step(
                ctx,
                _suite_step(ctx, "official_direct"),
                {**serve_inputs, "control": list(control)},
                lambda step: _step_official_direct(ctx, step, backends or {}),
            )
            _require_passed(steps["official_direct"], "official_direct")
            reference = float(steps["official_direct"]["al_reference"])
            steps["roundtrip"] = _control_step(
                ctx,
                _suite_step(ctx, "roundtrip"),
                {
                    **serve_inputs,
                    "control": list(control),
                    "reference_al": reference,
                    "torchspec": pins.TORCHSPEC_COMMIT,
                },
                lambda step: _step_roundtrip(ctx, step, backends or {}, reference),
            )
            _require_passed(steps["roundtrip"], "roundtrip")
            roundtrip_dir = controls_dir / steps["roundtrip"]["export"]["dir"]
            # The forward-only eval checks the training objective and taps against
            # what vLLM serves; it does not depend on the trainer/extractor split.
            steps["forward_eval"] = _control_step(
                ctx,
                _suite_step(ctx, "forward_eval"),
                {
                    "export": steps["roundtrip"]["export"]["content_sha256"],
                    "served_al": reference,
                    "draft_identity_sha256": ctx.resolved.draft_identity_sha256,
                    "dev_sha256": file_sha256(_dev_parquet(ctx)),
                    "image": ctx.train_image,
                },
                lambda step: _step_forward_eval(ctx, step, roundtrip_dir, reference),
            )
            _require_passed(steps["forward_eval"], "forward_eval")
        elif ctx.method == "dspark":
            logger.info("controls: %s has no official dspark draft; no official-draft steps", ctx.resolved.target.hf_id)
        community = community_control(ctx)
        if community is not None:
            steps["community_dflash2"] = _control_step(
                ctx,
                _suite_step(ctx, "community_dflash2"),
                {**serve_inputs, "control": list(community)},
                lambda step: _step_community(ctx, step, backends or {}),
            )
            _require_passed(steps["community_dflash2"], "community_dflash2")
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
        raise
    finally:
        unchanged = (
            error is None
            and existing is not None
            and existing.get("status") in CONTROL_PASSED
            and not ctx.controls_rerun
            and list(existing.get("step_order") or []) == list(steps)
            and _jsonable(existing.get("serving_backends")) == _jsonable(backends)
        )
        if unchanged:
            assert existing is not None
            logger.info("controls: every step reused; keeping the passed report (sha256 %s)", existing["sha256"][:12])
            controls_failure_path(ctx).unlink(missing_ok=True)
            ctx.controls = existing
        else:
            keep_passed = existing is not None and existing.get("status") in CONTROL_PASSED
            ctx.controls = _write_controls_report(ctx, steps, backends, error, keep_passed=keep_passed)
    logger.info("controls: %s (%s)", ctx.controls["status"], controls_report_path(ctx))


def _controls_current(ctx: RunContext, report: Mapping[str, Any]) -> bool:
    """Whether a passed controls report still describes the backends this run would use.

    A frozen Gate Spec fixes the backends; otherwise the report must match today's ``serving_backends.json``."""
    recorded = report.get("serving_backends") or {}
    frozen = _frozen_gate(ctx)
    if frozen is not None:
        target = (frozen.spec.get("serving") or {}).get("target_backends") or {}
        return _jsonable(target.get("source_sha256")) == _jsonable(recorded.get("source_sha256"))
    evidence = _evidence_path(ctx)
    if evidence is not None:
        provenance = recorded.get("provenance") or {}
        return (
            recorded.get("source") == "imported"
            and evidence.is_file()
            and provenance.get("evidence_sha256") == file_sha256(evidence)
        )
    path = ctx.gate_dir / "serving_backends.json"
    return path.is_file() and recorded.get("source_sha256") == file_sha256(path)


def stale_control_steps(ctx: RunContext) -> list[str]:
    """Draft-dependent control steps whose recorded inputs differ from this run's (draft identity, image)."""
    wanted = _jsonable(_recipe_inputs(ctx))
    stale = []
    for name in ("untrained_export", "gpu_gate"):
        path = ctx.resolved.paths.controls_dir / name / "result.json"
        inputs = _read_json(path).get("inputs") if path.is_file() else None
        if not isinstance(inputs, Mapping) or any(inputs.get(key) != value for key, value in wanted.items()):
            stale.append(name)
    return stale


def _require_controls(ctx: RunContext, backends: Mapping[str, Any]) -> dict[str, Any]:
    """The passed controls report a Gate Spec is frozen with.

    The Gate Spec only records backends that a control measured with."""
    report = ctx.controls or load_controls_report(ctx)
    if report is None or report.get("status") not in CONTROL_PASSED:
        state = "missing" if report is None else f"status {report.get('status')!r}"
        raise OrchestratorError(
            f"the {ctx.method} Gate Spec is frozen only after the controls passed, but the controls report is "
            f"{state} ({controls_report_path(ctx)}); run execution.phases=controls"
            f"{' (after the data phase)' if ctx.method == 'dspark' else ''} first"
        )
    if not backends.get("calibrated"):
        raise OrchestratorError(
            f"{ctx.gate_dir / 'serving_backends.json'} is missing: the Gate Spec freezes each arm's measured "
            "fastest legal target backend, never vLLM's default. Rerun the controls phase (runtime calibration, or "
            "execution.serving_backends_evidence) before freezing it."
        )
    recorded = (report.get("serving_backends") or {}).get("source_sha256")
    if recorded != backends.get("source_sha256"):
        raise OrchestratorError(
            "gate/serving_backends.json is not the calibration the controls measured with; rerun the controls "
            "phase so the controls and the frozen backends agree"
        )
    if ctx.resolved.gate.control_remeasure is not None:
        official = (report.get("steps") or {}).get("official_direct") or {}
        if not _positive(official.get("al_reference")):
            raise OrchestratorError(f"{controls_report_path(ctx)} records no control-subset AL reference")
    return report


def c32_report_only_evidence(ctx: RunContext, backends: Mapping[str, Any], report: Mapping[str, Any]) -> dict[str, Any]:
    """The runtime-calibration evidence an approved report-only C32 must rest on.

    With a public DSpark control, C32 may be demoted only when that control (an upper-bound probe) measured below
    ``c32_min_speedup`` at C32 on the calibrated backends. Without one, the recorded approval is the evidence."""
    floor = ctx.resolved.gate.speed.c32_min_speedup
    path = ctx.gate_dir / "serving_backends.json"
    curve: Mapping[str, Any] = {}
    if path.is_file() and file_sha256(path) == backends.get("source_sha256"):
        curve = (_read_json(path).get("provenance") or {}).get("runtime_curve") or {}
    if backends.get("source") != "measured" or not curve:
        raise OrchestratorError(
            "gate.speed.c32_report_only needs this node's measured runtime calibration (controls phase, source "
            f"'measured' with its runtime curve), got source {backends.get('source')!r}; C32 stays a hard gate"
        )
    if ctx.method != "dspark" or public_control(ctx) is None:
        return {
            "basis": "approval only: no public control to measure an upper bound with",
            "approval": ctx.resolved.gate.speed.c32_report_only_approval,
            "floor": floor,
            "controls_report_sha256": report.get("sha256"),
        }
    official = (curve.get("measured") or {}).get("32") or {}
    value = official.get("speedup")
    basis = "official DSpark control at C32 on the calibrated backends"
    if not _positive(value):
        raise OrchestratorError(f"the runtime calibration records no {basis}; C32 stays a hard gate")
    if float(value) >= floor:
        raise OrchestratorError(
            f"the {basis} is {float(value):.3f}x >= the C32 floor {floor:.2f}x: C32 is reachable at fixed K=7 on "
            "tuned backends, so it cannot become report-only"
        )
    return {"basis": basis, "speedup": value, "floor": floor, "controls_report_sha256": report.get("sha256")}


def _phase_gate(ctx: RunContext) -> None:
    gate_dir = ctx.gate_dir
    gate_mount = _same_path(gate_dir, read_only=False)
    _prepare_suite(ctx)

    frozen = _frozen_gate(ctx)
    if frozen is not None:
        ctx.gate = frozen
        return

    _disk(ctx, "gate")
    freeze_args = [
        "freeze-spec",
        "--method",
        ctx.method,
        "--suite-manifest",
        str(gate_dir / "gate_suite_manifest.json"),
        "--quality-concurrency",
        str(QUALITY_CONCURRENCY),
    ]
    # Frozen together with the thresholds; the controls measured with them too.
    backends = serving_backends(gate_dir)
    report = _require_controls(ctx, backends)
    control: dict[str, Any] | None = None
    if ctx.resolved.gate.control_remeasure is not None:
        # DSpark: the control-subset reference that every later eval session re-measures (+/-3%).
        official = report["steps"]["official_direct"]
        freeze_args += ["--control-al-reference", str(official["al_reference"])]
        repo, revision = _require_public_control(ctx)
        control = {
            "repo": repo,
            "revision": revision,
            "controls_report_sha256": report["sha256"],
            "controls_run_id": report.get("run_id"),
            "al_reference": official["al_reference"],
            "files": official.get("files"),
        }
    speed = ctx.resolved.gate.speed
    c32_evidence = None
    if speed.c32_report_only and speed.c32_report_only_approval:
        c32_evidence = c32_report_only_evidence(ctx, backends, report)
        freeze_args += ["--c32-report-only", speed.c32_report_only_approval]
    serving_json = gate_dir / "serving.json"
    model = ctx.setup.get("model") or {}
    _write_json(
        serving_json,
        {
            "image": pins.VLLM_BASE_REF,
            "image_id": ctx.base_image,
            "target_model": {
                "hf_id": ctx.resolved.target.hf_id,
                "revision": ctx.resolved.model.revision,
                "files_sha256": model.get("files"),
            },
            "target_backends": backends,
            "draft_attention_backend": ctx.resolved.serving.draft_attention_backend,
            "max_model_len": ctx.resolved.serving.max_model_len,
            "max_num_seqs": EVAL_MAX_NUM_SEQS,
            "env": {"VLLM_USE_V2_MODEL_RUNNER": "1"},
            "controls_report_sha256": report["sha256"],
            **({"official_control": control} if ctx.method == "dspark" else {}),
            "c32_report_only_evidence": c32_evidence,
        },
    )
    spec_path = gate_dir / "gate_spec.json"
    _job(
        ctx,
        "tool-freeze",
        "bench_spec.py",
        [*freeze_args, "--serving-json", str(serving_json), "--out", str(spec_path)],
        mounts=[gate_mount],
    )
    sha = file_sha256(spec_path)
    (gate_dir / "gate_spec.sha256").write_text(f"{sha}  gate_spec.json\n", encoding="utf-8")
    ctx.gate = GateArtifacts(spec_path=spec_path, spec_sha256=sha, spec=_read_json(spec_path))
    logger.info("gate: froze %s (sha256 %s)", spec_path, sha[:12])


# --------------------------------------------------------------------------- phase: train / export


def _require_training_prerequisites(ctx: RunContext) -> None:
    """The plan's order before any training: a frozen Gate Spec, passed controls that describe its backends,
    and the GPU gate and untrained probe of this recipe on this derived image."""
    first = "data,controls,gate" if ctx.method == "dspark" else "controls,gate"
    gate = ctx.gate or _frozen_gate(ctx)
    if gate is None:
        raise OrchestratorError(
            f"no frozen Gate Spec under {ctx.gate_dir}: the plan freezes it before any cold-start training. Run "
            f"execution.phases={first} first."
        )
    ctx.gate = gate
    report = ctx.controls or load_controls_report(ctx)
    if report is None or report.get("status") not in CONTROL_PASSED:
        state = "missing" if report is None else f"status {report.get('status')!r}"
        raise OrchestratorError(
            f"the controls report is {state} ({controls_report_path(ctx)}): the controls (untrained-export probe, "
            f"single-GPU hard gate, calibration) pass before any training. Run execution.phases={first} first."
        )
    if not _controls_current(ctx, report):
        raise OrchestratorError(
            "the passed controls measured with other serving backends than the frozen Gate Spec; rerun the "
            "controls phase"
        )
    steps = report.get("steps") or {}
    missing = [
        name for name in ("gpu_gate", "untrained_probe") if (steps.get(name) or {}).get("status") not in CONTROL_PASSED
    ]
    if missing:
        raise OrchestratorError(
            f"the controls report has no passed {', '.join(missing)}; rerun execution.phases=controls before training"
        )
    stale = stale_control_steps(ctx)
    if stale:
        raise OrchestratorError(
            f"the controls {', '.join(stale)} ran for another draft (algorithm, target, sequence length or serving "
            "settings) or derived image; rerun execution.phases=controls so this draft's export and single-GPU gate "
            "are probed before training"
        )
    ctx.controls = report


def train_eval_cache_bytes(ctx: RunContext) -> int:
    """What TorchSpec's eval hidden-state cache still has to write for this stage (disk-gate input)."""
    assert ctx.data is not None
    path = train_config.eval_cache_dir(ctx.resolved, ctx.data.dev_parquet)
    if train_config.eval_cache_complete(path, ctx.resolved.topology.trainers):
        return 0
    try:
        tokens = (_read_json(ctx.data.manifest).get("dev") or {}).get("total_tokens")
    except (OSError, ValueError, OrchestratorError):
        tokens = None
    scale = _hidden_bytes_scale(ctx.resolved)
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
        return math.ceil(tokens * _EVAL_CACHE_BYTES_PER_TOKEN * scale)
    return math.ceil(_EVAL_CACHE_FALLBACK_BYTES * scale)


def _stop_attachable(ctx: RunContext, attach: Any, *, reason: str) -> str:
    """Stop the stage's still-running training container instead of leaving it unsupervised."""
    stop = getattr(ctx.train_backend, "stop_attachable", None)
    name = getattr(getattr(attach, "state", None), "name", None) or "the stage's training container"
    if not callable(stop):
        return f"{name} may still be training unsupervised: stop it with 'docker stop {name}'"
    try:
        return str(stop(ctx, attach, reason=reason))
    except Exception as error:  # noqa: BLE001 - the refusal itself must still reach the user
        return f"stopping {name} failed ({error}); it may still be training unsupervised: 'docker stop {name}'"


def _phase_train(ctx: RunContext) -> None:
    if ctx.data is None:
        ctx.data = locate_data(ctx)
    if ctx.data is None:
        raise OrchestratorError(f"no frozen data pool under {ctx.resolved.paths.data_dir}; run the data phase first")
    assert_outside_controls(
        [ctx.data.train_parquet, ctx.data.dev_parquet], ctx.resolved.paths.controls_dir, "the training data"
    )
    _train_attempt(ctx)


def _train_attempt(ctx: RunContext) -> None:
    # A backend that can re-attach reports, before the GPU pre-flight, that this stage's own
    # training container (started by an earlier orchestrator process) still runs: its
    # processes are then ours, and everything else on the node is still foreign load.
    find_attachable = getattr(ctx.train_backend, "find_attachable", None)
    attach = find_attachable(ctx) if callable(find_attachable) else None
    try:
        _require_training_prerequisites(ctx)
        if attach is None:
            _preflight(ctx, "train", NODE_GPUS, eval_cache_bytes=train_eval_cache_bytes(ctx))
        else:
            owner: RunIdentity = getattr(attach, "identity", ctx.identity)
            report = ctx.runtime.gpu_check(owner, NODE_GPUS)
            ctx.report["gpu_checks"].append({"label": "train:attach", **report.to_dict()})
            if not report.ok:
                raise OrchestratorError(f"before train: {report.summary()}; not training next to foreign load")
            # The stage already holds part of its own peak, so a fresh-stage gate would count it
            # twice; the attached watchdog enforces the same live 200 GB floor from here on.
            ctx.report["disk_gates"].append(
                {"phase": "train", "skipped": "re-attach: the attached watchdog enforces the live disk floor"}
            )
            ctx.report["train_attach"] = {"run_id": owner.run_id, "stage_dir": str(getattr(attach, "stage_dir", ""))}
    except OrchestratorError as error:
        if attach is None:
            raise
        # A deterministic refusal: never leave the stage's training container running without a watchdog.
        note = _stop_attachable(ctx, attach, reason=f"re-attach refused: {error}")
        raise OrchestratorError(f"{error}; {note} (nothing foreign was killed)") from error
    except Exception:
        # A transient error (Docker, an unreadable file) must not kill a run that may have trained for hours.
        if attach is not None:
            name = getattr(getattr(attach, "state", None), "name", None) or "the stage's training container"
            logger.warning(
                "train: the re-attach pre-flight failed; %s keeps training, rerun the same command to re-attach", name
            )
        raise
    _accept_train_outcome(ctx, ctx.train_backend.run_stage(ctx))


def _accept_train_outcome(ctx: RunContext, outcome: TrainOutcome) -> None:
    controls = ctx.resolved.paths.controls_dir
    lineage_root = ctx.resolved.paths.lineage_root(outcome.lineage_id)
    if not _is_within(outcome.stage_dir, lineage_root):
        raise OrchestratorError(f"stage dir {outcome.stage_dir} is outside lineage {lineage_root}")
    assert_outside_controls(
        [outcome.final_checkpoint, outcome.draft_config, outcome.train_config], controls, "the trained stage"
    )
    rendered = yaml.safe_load(outcome.train_config.read_text(encoding="utf-8")) or {}
    check_training_inputs(rendered, controls)
    ctx.lineage_id = outcome.lineage_id
    ctx.train = outcome


def _require_train(ctx: RunContext) -> TrainOutcome:
    if ctx.train is None:
        if ctx.lineage_id is None:
            raise OrchestratorError(
                "this run has no lineage: include the train phase, or pass execution.run_dir=<run dir> to export or "
                "evaluate an existing stage"
            )
        _accept_train_outcome(ctx, ctx.train_backend.locate_stage(ctx))
    assert ctx.train is not None
    return ctx.train


def _export_and_validate(
    ctx: RunContext,
    *,
    label: str,
    checkpoint: Path,
    draft_config: Path,
    exports_root: Path,
    work: Path,
    aux_layers: Sequence[int],
    roles: tuple[str, str] = ("tool-export", "tool-validate"),
) -> ExportArtifacts:
    """``export_draft.py`` (convert, normalize, validate) into a fresh content address, then a re-validation.

    Shared by the export phase and the controls."""
    exports_root.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    result_json, validation = work / "export_result.json", work / "validation_report.json"
    layers = ",".join(str(layer) for layer in aux_layers)
    _job(
        ctx,
        roles[0],
        "export_draft.py",
        [
            "--method",
            ctx.method,
            "--checkpoint",
            str(checkpoint),
            "--config",
            str(draft_config),
            "--target-model-path",
            ctx.model_mount,
            "--exports-root",
            str(exports_root),
            "--torchspec-dir",
            str(ctx.torchspec_dir.resolve()),
            "--torchspec-commit",
            pins.TORCHSPEC_COMMIT,
            "--embedding-key",
            ctx.resolved.model.embedding_key,
            "--profile",
            ctx.resolved.target.export_profile(ctx.method),
            "--max-model-len",
            str(ctx.resolved.serving.max_model_len),
            "--aux-layers",
            layers,
            "--validation-report",
            str(validation),
            "--result-json",
            str(result_json),
        ],
        mounts=[
            _same_path(checkpoint),
            _same_path(draft_config),
            _same_path(exports_root, read_only=False),
            _same_path(work, read_only=False),
            _same_path(ctx.model_dir),
            _same_path(ctx.torchspec_dir),
        ],
        pythonpath=(str(ctx.torchspec_dir.resolve()),),
        image=ctx.train_image,
        log_name=f"{label}.log",
    )
    manifest = _read_json(result_json)
    export_dir = Path(str(manifest.get("export_dir", "")))
    if not export_dir.is_dir() or not _is_within(export_dir, exports_root) or export_dir == exports_root:
        raise OrchestratorError(f"export_draft.py reported export_dir={export_dir}, not a directory in {exports_root}")
    revalidation = _revalidate_export(
        ctx, export_dir, draft_config, aux_layers, work, role=roles[1], label=f"{label}-validate"
    )
    return ExportArtifacts(
        export_dir=export_dir,
        content_sha256=str(manifest.get("content_sha256", "")),
        manifest=manifest,
        validation_report=revalidation,
    )


def _revalidate_export(
    ctx: RunContext,
    export_dir: Path,
    draft_config: Path,
    aux_layers: Sequence[int],
    work: Path,
    *,
    role: str = "tool-validate",
    label: str = "export-validate",
) -> Path:
    """The strict pre-deploy validator (``validate_export.py --require-manifest``); returns its report."""
    work.mkdir(parents=True, exist_ok=True)
    revalidation = work / "revalidation_report.json"
    _job(
        ctx,
        role,
        "validate_export.py",
        [
            "--export-dir",
            str(export_dir),
            "--method",
            ctx.method,
            "--max-model-len",
            str(ctx.resolved.serving.max_model_len),
            "--target-model-path",
            ctx.model_mount,
            "--training-draft-config",
            str(draft_config),
            "--aux-layers",
            ",".join(str(layer) for layer in aux_layers),
            "--require-manifest",
            "--expected-torchspec-commit",
            pins.TORCHSPEC_COMMIT,
            "--embedding-key",
            ctx.resolved.model.embedding_key,
            "--profile",
            ctx.resolved.target.export_profile(ctx.method),
            "--report-out",
            str(revalidation),
        ],
        mounts=[
            _same_path(export_dir),
            _same_path(draft_config),
            _same_path(work, read_only=False),
            _same_path(ctx.model_dir),
        ],
        log_name=f"{label}.log",
    )
    return revalidation


def _phase_export(ctx: RunContext) -> None:
    train = _require_train(ctx)
    _disk(ctx, "export")
    ctx.export = _export_and_validate(
        ctx,
        label="export",
        checkpoint=train.final_checkpoint,
        draft_config=train.draft_config,
        exports_root=train.stage_dir / "exports",
        work=ctx.run_dir / "export",
        aux_layers=train.aux_layers,
    )


def export_model_tree_sha256(iter_dir: Path) -> str:
    """``export_draft.py``'s ``model_tree_sha256`` of a checkpoint's ``model/`` (relpath, bytes, sha256 lines)."""
    lines = []
    model_dir = Path(iter_dir) / "model"
    for item in sorted(model_dir.rglob("*"), key=lambda path: path.relative_to(iter_dir).as_posix()):
        if item.is_file():
            lines.append(f"{item.relative_to(iter_dir).as_posix()}\t{item.stat().st_size}\t{file_sha256(item)}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def stage_export(ctx: RunContext, train: TrainOutcome) -> ExportArtifacts:
    """The export of the located stage-final checkpoint, re-validated strictly before it is served.

    Only an export whose manifest names this checkpoint and whose hash matches qualifies."""
    exports_root = train.stage_dir / "exports"
    final = train.final_checkpoint.resolve()
    expected_tree: str | None = None
    rejected = []
    candidates = sorted(
        (path for path in exports_root.glob("*") if (path / "export_manifest.json").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        manifest = _read_json(candidate / "export_manifest.json")
        source = manifest.get("source_checkpoint") or {}
        if Path(str(source.get("iter_dir") or "")).resolve() != final:
            rejected.append(f"{candidate.name}: exported from {source.get('iter_dir')!r}")
            continue
        if expected_tree is None:
            expected_tree = export_model_tree_sha256(final)
        if source.get("model_tree_sha256") != expected_tree:
            rejected.append(f"{candidate.name}: its model tree hash differs from {final.name} on disk")
            continue
        report = _revalidate_export(ctx, candidate, train.draft_config, train.aux_layers, ctx.run_dir / "export")
        return ExportArtifacts(
            export_dir=candidate,
            content_sha256=str(manifest.get("content_sha256", candidate.name)),
            manifest=manifest,
            validation_report=report,
        )
    detail = f" ({'; '.join(rejected[:5])})" if rejected else ""
    raise OrchestratorError(
        f"no export of the stage-final checkpoint {final.name} under {exports_root}{detail}; run the export phase"
    )


# --------------------------------------------------------------------------- phase: eval


def speed_schedule(levels: Sequence[int], rounds: Mapping[int, int], aa_rounds: int) -> list[tuple[str, int, int, str]]:
    """``(kind, concurrency, round, arm)``: A/A baseline pairs first, then ABBA blocks.

    Even rounds run baseline then spec; odd rounds the reverse."""
    schedule: list[tuple[str, int, int, str]] = []
    for level in levels:
        for index in range(aa_rounds):
            schedule += [("aa-first", level, index, "baseline"), ("aa-second", level, index, "baseline")]
        for index in range(rounds[level]):
            order = ("baseline", "spec") if index % 2 == 0 else ("spec", "baseline")
            schedule += [("abba", level, index, arm) for arm in order]
    return schedule


def _phase_eval(ctx: RunContext) -> None:
    if ctx.gate is None:
        ctx.gate = _frozen_gate(ctx)
    if ctx.gate is None:
        raise OrchestratorError("no frozen Gate Spec under gate/; run the gate phase before eval")
    train = _require_train(ctx)
    if ctx.export is None:
        ctx.export = stage_export(ctx, train)
    _disk(ctx, "eval")
    select_eval_gpu(ctx, "eval")
    export_dir = ctx.export.export_dir
    out_dir = ctx.run_dir / "eval"
    log_dir = ctx.run_dir / "logs" / "servers"
    gate_dir = ctx.gate_dir
    draft_mount = str(Path(export_dir).resolve())
    inputs: dict[str, Any] = {}

    # Eager first, then graph: a load or graph-capture problem of the
    # export shows up here as a clear failure instead of as a low AL later.
    port = ctx.runtime.allocate_ports(1)[0]
    config = _server_config(ctx, "spec", port, arm="spec", mode="diagnostic", draft_mount=draft_mount)
    handle = _start_server(ctx, dataclasses.replace(config, eager=True), draft_dir=export_dir, log_dir=log_dir)
    try:
        probe, probe_ok = _quality(
            ctx,
            handle,
            gate_dir / "control_subset.jsonl",
            out_dir / "eager_probe.json",
            concurrency=1,
            limit=EAGER_PROBE_LIMIT,
        )
    finally:
        _stop(ctx, [handle], log_dir, suffix="-eager")
    ctx.report["eager_probe"] = {"valid": probe_ok, "al": (probe.get("macro") or {}).get("al")}
    if not probe_ok:
        raise OrchestratorError(
            f"the export {export_dir.name} fails its eager-mode probe (see {out_dir / 'eager_probe.json'}); fix the "
            "export or serving runtime before measuring it"
        )

    # Q (diagnostic, untimed): the gate suite, load invariance on the speed set, then the report-only Qwen3
    # recommended-sampling AL on the same prompts.
    quality_prompts = gate_dir / "gate_suite.jsonl"
    report_only: dict[str, Path] = {}
    port = ctx.runtime.allocate_ports(1)[0]
    config = _server_config(ctx, "spec", port, arm="spec", mode="diagnostic", draft_mount=draft_mount)
    handle = _start_server(ctx, config, draft_dir=export_dir, log_dir=log_dir)
    try:
        inputs["quality"] = out_dir / "quality.json"
        multi_turn = suite_multi_turn(ctx)
        _quality(
            ctx, handle, quality_prompts, inputs["quality"], concurrency=QUALITY_CONCURRENCY, multi_turn=multi_turn
        )
        inputs["load_invariance"] = []
        for level in ctx.resolved.gate.speed.concurrency:
            out = out_dir / f"load_invariance_c{level}.json"
            _, ok = _quality(ctx, handle, gate_dir / "speed_prompts.jsonl", out, concurrency=level)
            # A window that fails its assertions (preemptions, counter mismatch, errors) is void:
            # aggregate marks the load-invariance item invalid instead of using its AL.
            ctx.report.setdefault("load_invariance", []).append({"concurrency": level, "valid": ok})
            inputs["load_invariance"].append(out)
        for entry in report_only_sampling(ctx.gate.spec):
            out = out_dir / f"report_only_{entry['name']}_al.json"
            _quality(
                ctx,
                handle,
                quality_prompts,
                out,
                concurrency=QUALITY_CONCURRENCY,
                sampling=entry,
                multi_turn=multi_turn,
            )
            report_only[f"{entry['name']}_al"] = out
    finally:
        _stop(ctx, [handle], log_dir, suffix="-quality")
    sensitivity = humaneval_sensitivity(ctx, inputs["quality"])
    if sensitivity is not None:
        ctx.report["humaneval_decontamination"] = sensitivity
    if ctx.resolved.gate.control_remeasure is not None:
        control_dir = official_control_dir(ctx)
        port = ctx.runtime.allocate_ports(1)[0]
        config = _server_config(
            ctx, "ctrl", port, arm="spec", mode="diagnostic", draft_mount=str(control_dir.resolve())
        )
        handle = _start_server(ctx, config, draft_dir=control_dir, log_dir=log_dir)
        try:
            inputs["control"] = out_dir / "control.json"
            _quality(ctx, handle, gate_dir / "control_subset.jsonl", inputs["control"], concurrency=QUALITY_CONCURRENCY)
        finally:
            _stop(ctx, [handle], log_dir, suffix="-control")

    # C: T=0 traces (baseline, baseline after a restart, spec) plus GSM8K per arm.
    traces: dict[str, Path] = {}
    gsm8k: dict[str, Path] = {}
    gsm8k_t1: dict[str, Path] = {}
    for label, arm in (("baseline", "baseline"), ("baseline_restart", "baseline"), ("spec", "spec")):
        port = ctx.runtime.allocate_ports(1)[0]
        mount = None if arm == "baseline" else draft_mount
        config = _server_config(
            ctx, "base" if arm == "baseline" else "spec", port, arm=arm, mode="timing", draft_mount=mount
        )
        handle = _start_server(ctx, config, draft_dir=None if arm == "baseline" else export_dir, log_dir=log_dir)
        try:
            traces[label] = out_dir / f"trace_{label}.json"
            trace_args = [
                "correctness-trace",
                *_server_args(handle),
                "--prompts",
                str(gate_dir / "speed_prompts.jsonl"),
                "--arm",
                arm,
                "--max-tokens",
                str(ctx.resolved.gate.max_tokens),
                "--top-logprobs",
                str(ctx.resolved.gate.correctness.top_logprobs),
                "--label",
                label,
            ]
            _bench(ctx, f"trace-{label}", "bench_spec.py", trace_args, traces[label])
            if label != "baseline_restart":
                gsm8k[arm] = out_dir / f"gsm8k_{arm}.jsonl"
                gsm8k_args = [
                    "run",
                    *_server_args(handle),
                    "--arm",
                    arm,
                    "--data",
                    str(ctx.resolved.paths.gsm8k_dir / "gsm8k_test.jsonl"),
                    "--max-tokens",
                    str(ctx.resolved.gate.max_tokens),
                    "--summary-out",
                    str(out_dir / f"gsm8k_{arm}.summary.json"),
                ]
                _bench(ctx, f"gsm8k-{arm}", "gsm8k_eval.py", gsm8k_args, gsm8k[arm], parse=False)
                # Report-only: T=1 accuracy, sampled with a fixed seed per question and sample.
                gsm8k_t1[arm] = out_dir / f"gsm8k_t1_{arm}.jsonl"
                t1_args = [
                    *gsm8k_args[: gsm8k_args.index("--summary-out")],
                    *_sampling_args({"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}),
                    "--samples",
                    str(GSM8K_T1_SAMPLES),
                    "--summary-out",
                    str(out_dir / f"gsm8k_t1_{arm}.summary.json"),
                ]
                _bench(ctx, f"gsm8k-t1-{arm}", "gsm8k_eval.py", t1_args, gsm8k_t1[arm], parse=False)
        finally:
            _stop(ctx, [handle], log_dir, suffix=f"-{label}")
    inputs["correctness"] = out_dir / "correctness.json"
    _bench(
        ctx,
        "correctness-check",
        "bench_spec.py",
        [
            "correctness-check",
            "--reference",
            str(traces["baseline"]),
            "--baseline-repeat",
            str(traces["baseline_restart"]),
            "--spec",
            str(traces["spec"]),
            "--eos-token-ids",
            ",".join(str(token) for token in ctx.resolved.target.eos_token_ids),
        ],
        inputs["correctness"],
        network="none",
    )
    inputs["gsm8k"] = out_dir / "gsm8k_compare.json"
    _bench(
        ctx,
        "gsm8k-compare",
        "gsm8k_eval.py",
        ["compare", "--baseline", str(gsm8k["baseline"]), "--spec", str(gsm8k["spec"])],
        inputs["gsm8k"],
        network="none",
    )
    if gsm8k_t1:
        report_only["gsm8k_t1"] = out_dir / "gsm8k_t1_compare.json"
        _bench(
            ctx,
            "gsm8k-t1-compare",
            "gsm8k_eval.py",
            ["compare", "--baseline", str(gsm8k_t1["baseline"]), "--spec", str(gsm8k_t1["spec"])],
            report_only["gsm8k_t1"],
            network="none",
        )

    # S: timing mode, same GPU, a fresh server per block; foreign load voids a window.
    inputs["speed"] = _speed_pass(ctx, export_dir, out_dir, log_dir)
    # Report-only: C1 speedup at the Qwen3 recommended sampling (never a gate).
    for entry in report_only_sampling(ctx.gate.spec):
        name = f"ro-{entry['name']}"
        (result,) = _speed_pass(ctx, export_dir, out_dir, log_dir, sampling=entry, name=name)
        report_only[f"{entry['name']}_c1_speedup"] = result

    args = ["aggregate", "--gate-spec", str(ctx.gate.spec_path)]
    for key in ("quality", "control", "correctness", "gsm8k"):
        if key in inputs:
            args += [f"--{key}", str(inputs[key])]
    args += ["--speed", *[str(path) for path in inputs["speed"]]]
    speed_errors = _write_speed_errors(ctx, out_dir)
    if speed_errors is not None:
        args += ["--speed-errors", str(speed_errors)]
    if inputs.get("load_invariance"):
        args += ["--load-invariance", *[str(path) for path in inputs["load_invariance"]]]
    if report_only:
        args += ["--report-only", *[f"{key}={path}" for key, path in report_only.items()]]
    ctx.eval_summary, _ = _bench(ctx, "aggregate", "bench_spec.py", args, out_dir / "eval_summary.json", network="none")


def humaneval_sensitivity(ctx: RunContext, quality_path: Path) -> dict[str, Any] | None:
    """HumanEval AL split by gate-suite contamination of the training pool (report only).

    Compares the rows the pool overlaps (``data/pool/gate_hits.jsonl``) with the clean rows."""
    if ctx.resolved.data.gate_suite_decontamination != "record":
        return None
    hits_path = _data_dirs(ctx)["pool"] / "gate_hits.jsonl"
    responses = responses_path(quality_path)
    if not hits_path.is_file() or not responses.is_file():
        return None
    # Pool ranks the run trained on: every rank (an epoch is one pass over the whole pool).
    pool_ranks = ctx.resolved.data.pool_size
    contaminated = set()
    for line in hits_path.read_text(encoding="utf-8").splitlines():
        hit = json.loads(line) if line.strip() else {}
        label = str(hit.get("item", "")).split("#", 1)[0]
        rank = hit.get("rank")
        if (
            hit.get("task") == "humaneval"
            and hit.get("split") == "pool"
            and isinstance(rank, int)
            and rank < pool_ranks
        ):
            if label.isdigit():
                contaminated.add(f"humaneval/{int(label):05d}")
    totals = {"hit": [0, 0, 0], "clean": [0, 0, 0]}  # rows, spec steps, accepted draft tokens
    for line in responses.read_text(encoding="utf-8").splitlines():
        record = json.loads(line) if line.strip() else {}
        spec: Mapping[str, Any] = record["spec"] if isinstance(record.get("spec"), Mapping) else {}
        steps, accepted = spec.get("num_spec_steps"), spec.get("num_accepted_draft_tokens")
        if record.get("task") != "humaneval" or not isinstance(steps, int) or not isinstance(accepted, int):
            continue
        group = totals["hit" if record.get("row_id") in contaminated else "clean"]
        group[0], group[1], group[2] = group[0] + 1, group[1] + steps, group[2] + accepted
    if not totals["hit"][0] + totals["clean"][0]:
        return None
    return {
        "pool_ranks": pool_ranks,
        "contaminated_items": len(contaminated),
        "rows": {name: values[0] for name, values in totals.items()},
        "al": {name: (1.0 + values[2] / values[1]) if values[1] else None for name, values in totals.items()},
        "rule": "pooled AL of HumanEval rows whose prompt the training pool overlaps (13-gram) vs the clean rows",
    }


def _write_speed_errors(ctx: RunContext, out_dir: Path) -> Path | None:
    """Request errors seen on spec-arm timing windows: correctness evidence, never retried away."""
    errors = ctx.report.get("speed_request_errors") or []
    path = out_dir / "speed_errors.json"
    _write_json(path, {"schema": "dflash_family_speed_errors_v1", "windows": errors})
    return path


def report_only_sampling(gate_spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The frozen Gate Spec's report-only sampling settings (Qwen3 non-thinking recommended)."""
    entries = []
    for entry in (gate_spec.get("sampling") or {}).get("report_only") or []:
        if not isinstance(entry, Mapping) or not str(entry.get("name") or "").isidentifier():
            raise OrchestratorError(f"Gate Spec report-only sampling entry {entry!r} needs an identifier name")
        missing = [key for key in ("temperature", "top_p", "top_k", "min_p") if key not in entry]
        if missing:
            raise OrchestratorError(f"Gate Spec report-only sampling {entry['name']} lacks {missing}")
        if float(entry["min_p"]) > 0:
            raise OrchestratorError("min_p > 0 is rejected by vLLM speculative decoding; it can never be measured")
        entries.append(dict(entry))
    return entries


def _speed_pass(
    ctx: RunContext,
    export_dir: Path,
    out_dir: Path,
    log_dir: Path,
    *,
    sampling: Mapping[str, Any] | None = None,
    name: str = "speed",
) -> list[Path]:
    """Paired timing windows per concurrency, then ``speed-compare``.

    The gated pass (``sampling=None``) runs the frozen T=0 protocol; a report-only pass measures C1 only."""
    speed = ctx.resolved.gate.speed
    report_only = sampling is not None
    levels = (1,) if report_only else tuple(speed.concurrency)
    rounds = {level: speed.c1_rounds if level == 1 else speed.c8_c32_rounds for level in levels}
    windows: dict[tuple[str, int, int, str], Path] = {}
    for kind, level, round_index, arm in speed_schedule(levels, rounds, 0 if report_only else AA_ROUNDS):
        label = f"{name}-{kind}-c{level}-r{round_index}-{arm}"
        windows[(kind, level, round_index, arm)] = _speed_window(
            ctx,
            label,
            level=level,
            round_index=round_index,
            arm=arm,
            export_dir=export_dir,
            out_dir=out_dir,
            log_dir=log_dir,
            sampling=sampling,
        )
    extension = ((ctx.gate.spec.get("speed") or {}).get("inconclusive_extension") or {}) if ctx.gate else {}
    per_extension = int(extension.get("rounds_per_extension") or SPEED_EXTENSION_ROUNDS)
    factor = float(extension.get("max_total_rounds_factor") or SPEED_MAX_ROUNDS_FACTOR)
    results = []
    for level in levels:

        def pick(kind: str, arm: str | None, level: int = level) -> list[str]:
            return [
                str(path)
                for (k, c, _, a), path in sorted(windows.items())
                if k == kind and c == level and (arm is None or a == arm)
            ]

        out = out_dir / f"{name.replace('-', '_')}_c{level}.json"
        total = rounds[level]
        while True:
            args = ["speed-compare", "--baseline", *pick("abba", "baseline"), "--spec", *pick("abba", "spec")]
            if pick("aa-first", None):
                args += ["--aa-first", *pick("aa-first", None), "--aa-second", *pick("aa-second", None)]
            if report_only:
                args += ["--min-rounds", str(rounds[level])]
            compared, _ = _bench(ctx, f"{name}-compare-c{level}", "bench_spec.py", args, out, network="none")
            decision = compared.get("decision")
            cap = math.floor(factor * rounds[level])
            if decision != "inconclusive" or report_only or total + per_extension > cap:
                break
            # Inconclusive is not a fail: add ABBA rounds (continuing indices keep the AB/BA balance)
            # and compare again on every window, up to the frozen cap.
            logger.warning("%s C%d inconclusive after %d rounds; adding %d rounds", name, level, total, per_extension)
            for round_index in range(total, total + per_extension):
                order = ("baseline", "spec") if round_index % 2 == 0 else ("spec", "baseline")
                for arm in order:
                    label = f"{name}-abba-c{level}-r{round_index}-{arm}"
                    windows[("abba", level, round_index, arm)] = _speed_window(
                        ctx,
                        label,
                        level=level,
                        round_index=round_index,
                        arm=arm,
                        export_dir=export_dir,
                        out_dir=out_dir,
                        log_dir=log_dir,
                        sampling=sampling,
                    )
            total += per_extension
        if total != rounds[level]:
            ctx.report.setdefault("speed_extensions", []).append(
                {"pass": name, "concurrency": level, "rounds": total, "minimum": rounds[level], "decision": decision}
            )
        results.append(out)
    return results


def _speed_window(
    ctx: RunContext,
    label: str,
    *,
    level: int,
    round_index: int,
    arm: str,
    export_dir: Path,
    out_dir: Path,
    log_dir: Path,
    sampling: Mapping[str, Any] | None = None,
) -> Path:
    """One timed window on a fresh server; foreign GPU load, draft-eager or a bench violation voids it."""
    speed = ctx.resolved.gate.speed
    sampling_args = _sampling_args(sampling) if sampling is not None else ["--temperature", str(speed.temperature)]
    role = "base" if arm == "baseline" else "spec"
    draft_mount = None if arm == "baseline" else str(Path(export_dir).resolve())
    out = out_dir / f"{label}.json"
    for attempt in range(1, WINDOW_ATTEMPTS + 1):
        gpu = select_eval_gpu(ctx, f"{label}:before")
        port = ctx.runtime.allocate_ports(1)[0]
        config = _server_config(ctx, role, port, arm=arm, mode="timing", draft_mount=draft_mount)
        handle = _start_server(ctx, config, draft_dir=None if arm == "baseline" else export_dir, log_dir=log_dir)
        reasons: list[str] = []
        try:
            result, ok = _bench(
                ctx,
                label,
                "bench_spec.py",
                [
                    "speed-window",
                    *_server_args(handle),
                    *sampling_args,
                    "--prompts",
                    str(ctx.gate_dir / "speed_prompts.jsonl"),
                    "--arm",
                    arm,
                    "--round",
                    str(round_index),
                    "--concurrency",
                    str(level),
                    "--max-tokens",
                    str(speed.max_tokens),
                    "--warmup",
                    str(max(2, speed.warmup_requests_per_concurrency) * level),
                    "--num-spec-tokens",
                    str(ctx.resolved.num_speculative_tokens),
                    "--label",
                    label,
                ],
                out,
            )
            if not ok or result.get("valid") is False:
                reasons += [str(v) for v in result.get("violations") or ["bench_spec marked the window invalid"]]
            reasons += serving.check_server_log(handle, ctx.runtime.server_log(handle))
            failed = [row for row in result.get("requests") or [] if isinstance(row, Mapping) and row.get("error")]
            if arm == "spec" and failed:
                # Failed requests of the speculative server are a correctness (C) failure, recorded
                # for aggregate; retrying the window must not make them disappear.
                ctx.report.setdefault("speed_request_errors", []).append(
                    {
                        "label": label,
                        "attempt": attempt,
                        "concurrency": level,
                        "errors": len(failed),
                        "examples": [str(row.get("error"))[:300] for row in failed[:3]],
                    }
                )
        finally:
            _stop(ctx, [handle], log_dir, suffix=f"-{label}-a{attempt}")
        after = ctx.runtime.gpu_check(ctx.identity, [gpu])
        ctx.report["gpu_checks"].append({"label": f"{label}:after", **after.to_dict()})
        if not after.ok:
            reasons.append(f"external GPU load during the window: {after.summary()}")
        ctx.report["windows"].append({"label": label, "attempt": attempt, "valid": not reasons, "reasons": reasons})
        if not reasons:
            return out
        logger.warning("%s attempt %d discarded: %s", label, attempt, "; ".join(reasons))
        out.rename(out.with_name(f"{out.stem}.discarded-{attempt}.json"))
    raise OrchestratorError(f"{label}: no valid timing window in {WINDOW_ATTEMPTS} attempts; see the report windows")


# --------------------------------------------------------------------------- phase: report


def _pins(target: TargetSpec = targets.QWEN3_4B) -> dict[str, Any]:
    return {
        "torchspec_repo": pins.TORCHSPEC_REPO,
        "torchspec_commit": pins.TORCHSPEC_COMMIT,
        "vllm_base_ref": pins.VLLM_BASE_REF,
        "vllm_base_digest": pins.VLLM_BASE_DIGEST,
        "vllm_base_image_id": pins.VLLM_BASE_IMAGE_ID,
        "qwen3_4b_revision": pins.QWEN3_4B_REVISION,
        "target": {"hf_id": target.hf_id, "revision": target.revision},
        "tulu3_sft_mixture": list(pins.TULU3_SFT_MIXTURE),
        "open_perfectblend": list(pins.OPEN_PERFECTBLEND),
        "eval_suites": {"spec-bench": pins.SPEC_BENCH_COMMIT, "deepspec": pins.DEEPSPEC_COMMIT},
        "derived_image_repo": pins.DERIVED_IMAGE_REPO,
        "torchspec_deps_lock_sha256": pins.TORCHSPEC_DEPS_LOCK_SHA256,
        "official_dspark_control": None if (control := target.official_control("dspark")) is None else list(control),
        "community_dflash2_control": None if (control := target.official_control("dflash2")) is None else list(control),
    }


def publishable_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """The resolved recipe without machine-local paths (model dir, run root, cache, models dir)."""
    out = json.loads(json.dumps(recipe, default=str))
    model = out.get("model")
    if isinstance(model, dict) and model.get("target_model_path"):
        model["target_model_path"] = Path(str(model["target_model_path"])).name
    training = out.get("training")
    if isinstance(training, dict) and "output_dir" in training:
        training["output_dir"] = "<RUN_ROOT>"
    execution = out.get("execution")
    if isinstance(execution, dict):
        for key in ("cache_dir", "models_dir", "serving_backends_evidence"):
            if execution.get(key):
                execution[key] = f"<{key}>"
    return out


def _phase_report(ctx: RunContext) -> None:
    gates = gate_verdicts(ctx.eval_summary)
    ctx.report["gates"] = gates
    if gates:
        ctx.report["status"] = "evaluated"


def _populate_report(ctx: RunContext) -> None:
    """Fill every section the run produced (on success and on failure)."""
    root = ctx.resolved.paths.run_root
    report, setup = ctx.report, ctx.setup
    report["lineage_id"] = ctx.lineage_id
    report["environment"] = {
        "base_image": setup.get("base_image"),
        "derived_image": setup.get("derived_image"),
        "deps_lock": {k: v for k, v in (setup.get("deps_lock") or {}).items() if k != "path"},
        "runtime_versions": setup.get("runtime_versions"),
        "torchspec": {k: v for k, v in (setup.get("torchspec") or {}).items() if k != "path"},
    }
    model = setup.get("model") or {}
    report["target_model"] = {
        "name": model.get("name"),
        "revision": model.get("revision"),
        "files_sha256": model.get("files"),
    }
    if ctx.data is not None:
        report["data"] = {
            "manifest": _relative(ctx.data.manifest, root),
            "manifest_sha256": ctx.data.manifest_sha256,
            "train_parquet": _relative(ctx.data.train_parquet, root),
            "train_sha256": ctx.data.train_sha256,
            "train_rows": ctx.data.train_rows,
            "dev_parquet": _relative(ctx.data.dev_parquet, root),
            "dev_sha256": ctx.data.dev_sha256,
            "dev_rows": ctx.data.dev_rows,
            "pool_manifest_sha256": ctx.data.pool_manifest_sha256,
        }
    if ctx.controls is not None:
        steps = ctx.controls.get("steps") or {}
        report["controls"] = {
            "path": _relative(controls_report_path(ctx), root),
            "sha256": ctx.controls.get("sha256"),
            "status": ctx.controls.get("status"),
            "serving_backends_source": (ctx.controls.get("serving_backends") or {}).get("source"),
            "steps": {name: (step or {}).get("status") for name, step in steps.items()},
            **(
                {"al_reference": (steps.get("official_direct") or {}).get("al_reference")}
                if ctx.method == "dspark"
                else {}
            ),
        }
    if ctx.gate is not None:
        report["gate_spec"] = {
            "path": _relative(ctx.gate.spec_path, root),
            "sha256": ctx.gate.spec_sha256,
            "suite": (ctx.gate.spec.get("suite") or {}).get("name"),
            "target_backends_source": (
                ((ctx.gate.spec.get("serving") or {}).get("target_backends") or {}).get("source")
            ),
        }
    if ctx.train is not None:
        report["training"] = {
            "stage_dir": _relative(ctx.train.stage_dir, root),
            "final_checkpoint": _relative(ctx.train.final_checkpoint, root),
            "checkpoint_sha256": ctx.train.checkpoint_sha256,
            "draft_config_sha256": ctx.train.draft_config_sha256,
            "train_config_sha256": ctx.train.train_config_sha256,
            "aux_layers": list(ctx.train.aux_layers),
            "details": dict(ctx.train.details),
        }
    if ctx.export is not None:
        report["export"] = {
            "dir": _relative(ctx.export.export_dir, root),
            "content_sha256": ctx.export.content_sha256,
            "validation_report": _relative(ctx.export.validation_report, root),
        }
    if ctx.eval_summary is not None:
        report["eval"] = ctx.eval_summary
    report["servers"] = ctx.servers
    report["serving_memory"] = {
        f"{server.get('role')}:{server.get('mode')}": server.get("memory")
        for server in ctx.servers
        if server.get("role") in ("base", "spec") and server.get("memory")
    }
    report["finished_at_utc"] = utc_timestamp()


def _write_reports(ctx: RunContext) -> Path:
    _populate_report(ctx)
    path = ctx.run_dir / "report.json"
    _write_json(path, ctx.report)
    stage_dir = ctx.stage_dir
    # The stage report is the run's published result, so it is only (re)written by a run that located the
    # stage and produced eval verdicts.
    if (
        stage_dir is not None
        and stage_dir.is_dir()
        and "report" in ctx.report["phases_completed"]
        and ctx.train is not None
        and ctx.eval_summary is not None
    ):
        _write_json(stage_dir / "report.json", ctx.report)
    return path


# --------------------------------------------------------------------------- new-lineage check and cost


def warn_new_lineage(resolved: ResolvedRun) -> None:
    """Before any GPU work of a run that opens a new lineage: say so when an earlier run did not complete."""
    if "train" in resolved.phases and resolved.lineage.lineage_id is None:
        lineage.warn_unfinished_lineages(resolved, ignore_running=True)


#: Planning constants of the cost projection where nothing was measured on this node yet.
PROJECTION_GEN_TOKENS_PER_S = 140_000.0
PROJECTION_MEAN_OUTPUT_TOKENS: Mapping[str, float] = {"dspark": 800.0, "dflash2": 900.0}
PROJECTION_LAUNCH_HOURS = 0.4
#: Controls (hours, GPUs): DSpark's forward-only eval holds the whole node; the rest is one GPU.
PROJECTION_CONTROLS: Mapping[str, tuple[float, int]] = {"dspark": (3.0, 8), "dflash2": (1.5, 1)}
#: Eval (hours on one GPU): the suite, the C/S passes and the ABBA rounds.
PROJECTION_EVAL_HOURS = 5.0


def projected_cost(ctx: RunContext) -> dict[str, Any]:
    """Projected wall-clock, GPU-hours and peak disk of the GPU phases this run requests.

    Training uses the newest measured rate of a completed stage, else the bring-up capacity."""
    from quark.experimental.speculative_decoding.dflash_family import stage_backend

    resolved = ctx.resolved
    phases: dict[str, dict[str, Any]] = {}
    for phase in resolved.phases:
        hours, gpus, basis = 0.0, 0, ""
        if phase == "data":
            frozen = resolved.source_manifest_status == "frozen"
            rows = resolved.stage.train_rows if frozen else int(resolved.data.pilot_size or 0)
            reuse = frozen and whole_pool_rows(_data_dirs(ctx)["final"]) is not None
            if not reuse and rows:
                generated = generation_end(rows, resolved.data.pool_size) + resolved.data.dev_size
                tokens = 1.1 * generated * PROJECTION_MEAN_OUTPUT_TOKENS[resolved.method]
                hours, gpus = tokens / (3600.0 * PROJECTION_GEN_TOKENS_PER_S) + PROJECTION_LAUNCH_HOURS, len(NODE_GPUS)
                basis = f"{generated} generated rows at {PROJECTION_GEN_TOKENS_PER_S:.0f} tok/s (planning rate)"
            else:
                basis = "frozen pool reused"
        elif phase == "controls":
            try:
                report = load_controls_report(ctx)
                reusable = (
                    report is not None and report.get("status") in CONTROL_PASSED and not stale_control_steps(ctx)
                )
            except OrchestratorError:
                reusable = False
            if reusable:
                basis = "passed controls of this draft are reused"
            else:
                hours, gpus = PROJECTION_CONTROLS[resolved.method]
                basis = "upper bound; passed steps are reused"
        elif phase == "train":
            baseline = stage_backend.throughput_baseline(resolved)
            if baseline is not None:
                rate, basis = baseline.samples_per_s, f"measured {baseline.source}"
            else:
                rate = resolved.topology.trainers * stage_backend.BRINGUP_TRAINER_CAPACITY[resolved.method]
                basis = "GPU bring-up per-trainer capacity"
            hours = resolved.stage.cumulative_sample_passes / (3600.0 * rate) + PROJECTION_LAUNCH_HOURS
            gpus = resolved.topology.world_size
        elif phase == "eval":
            hours, gpus = PROJECTION_EVAL_HOURS, 1
            basis = "planning estimate"
        else:
            continue
        phases[phase] = {
            "wall_hours": round(hours, 2),
            "gpus": gpus,
            "gpu_hours": round(hours * gpus, 2),
            "peak_disk_bytes": predicted_peak_bytes(phase, resolved) if hours else 0,
            "basis": basis,
        }
    return {
        "phases": phases,
        "wall_hours": round(sum(entry["wall_hours"] for entry in phases.values()), 2),
        "gpu_hours": round(sum(entry["gpu_hours"] for entry in phases.values()), 2),
        "approved_gpu_hours": resolved.approved_gpu_hours,
    }


def check_projected_cost(ctx: RunContext) -> None:
    """Show the projection before any GPU work; stop when it exceeds ``execution.approved_gpu_hours``."""
    projection = projected_cost(ctx)
    ctx.report["projection"] = projection
    logger.info(
        "projected cost of phases %s: %.1f h wall, %.1f GPU-h (approved: %s)",
        ",".join(projection["phases"]),
        projection["wall_hours"],
        projection["gpu_hours"],
        "no quota set" if projection["approved_gpu_hours"] is None else f"{projection['approved_gpu_hours']} GPU-h",
    )
    approved = projection["approved_gpu_hours"]
    if approved is not None and projection["gpu_hours"] > approved:
        raise ApprovalRequired(
            f"the requested phases project to {projection['gpu_hours']} GPU-hours ({projection['wall_hours']} h "
            f"wall) on this shared node, above the approved execution.approved_gpu_hours={approved}; confirm with "
            "the user and raise the quota, or run fewer phases"
        )


# --------------------------------------------------------------------------- entry point


def default_train_backend() -> TrainBackend:
    """The TorchSpec stage backend (:class:`.stage_backend.TorchSpecStageBackend`), imported on use.

    It plans and records the stage, supervises training, verifies a resume and judges metrics."""
    from quark.experimental.speculative_decoding.dflash_family import stage_backend

    backend: TrainBackend = stage_backend.default_train_backend()
    return backend


PHASE_FUNCTIONS: Mapping[str, Callable[[RunContext], None]] = {
    "data": _phase_data,
    "controls": _phase_controls,
    "gate": _phase_gate,
    "train": _phase_train,
    "export": _phase_export,
    "eval": _phase_eval,
    "report": _phase_report,
}


def run(
    resolved: ResolvedRun | Mapping[str, Any],
    *,
    runtime: Runtime | None = None,
    train_backend: TrainBackend | None = None,
    setup_manifest: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    user: str | None = None,
) -> dict[str, Any]:
    """Run the selected phases of one DSpark/DFlash2 run and return its ``dflash_family_report_v1`` report.

    ``resolved`` may be a raw recipe mapping; ``runtime``, ``train_backend``, ``setup_manifest``, ``run_id`` and
    ``user`` default sensibly."""
    run_cfg = resolve(resolved) if isinstance(resolved, Mapping) else resolved
    identity = RunIdentity(user or current_user(), run_cfg.method, run_id or new_run_id(run_cfg.method))
    # The refusals and warnings are decided before anything touches a GPU or the disk.
    check_mixture_frozen(run_cfg)
    warn_new_lineage(run_cfg)
    if setup_manifest is None:
        setup_manifest = setup_env.load_setup_manifest(
            run_cfg.paths.cache_dir, run_cfg.method, run_cfg.paths.base_model_dir.name
        )
        setup_env.verify_setup(setup_manifest, model_dir=run_cfg.paths.base_model_dir)
    recorded_model = Path(str((setup_manifest.get("model") or {}).get("path", "")))
    if recorded_model.resolve() != run_cfg.paths.base_model_dir.resolve():
        raise OrchestratorError(
            f"setup verified {recorded_model}, not {run_cfg.paths.base_model_dir}; rerun setup with "
            f"--method {run_cfg.method} --base_model {run_cfg.paths.base_model_dir}"
        )
    deviations = list(run_cfg.deviations)
    resolved_view = run_cfg.as_dict()
    resolved_view.pop("paths", None)  # machine-local; the report keeps run-root-relative paths only
    resolved_view["recipe"] = publishable_recipe(resolved_view.get("recipe") or {})
    if isinstance(resolved_view.get("model"), dict):
        resolved_view["model"]["target_model_path"] = run_cfg.paths.base_model_dir.name
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "running",
        "method": run_cfg.method,
        "run_id": identity.run_id,
        "phases_requested": list(run_cfg.phases),
        "phases_completed": [],
        "started_at_utc": utc_timestamp(),
        "pins": _pins(run_cfg.target),
        "recipe_sha256": run_cfg.recipe_sha256,
        "deviations": deviations,
        "resolved": resolved_view,
        "gates": {},
        "disk_gates": [],
        "gpu_checks": [],
        "windows": [],
        "jobs": [],
    }
    active_runtime: Runtime = runtime or DockerRuntime()
    ctx = RunContext(
        resolved=run_cfg,
        identity=identity,
        runtime=active_runtime,
        train_backend=train_backend or default_train_backend(),
        setup=setup_manifest,
        assets=find_assets(),
        report=report,
        lineage_id=run_cfg.lineage.lineage_id,
    )
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("DFlash-family %s run %s: phases %s", run_cfg.method, identity.run_id, run_cfg.phases)
    try:
        check_projected_cost(ctx)
        for phase in run_cfg.phases:
            logger.info("phase %s", phase)
            PHASE_FUNCTIONS[phase](ctx)
            report["phases_completed"].append(phase)
        if report["status"] == "running":
            report["status"] = "completed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            removed = active_runtime.cleanup(identity)
            if removed:
                report["cleaned_up_containers"] = removed
        finally:
            path = _write_reports(ctx)
            logger.info("report: %s (status=%s)", path, report["status"])
    return report
