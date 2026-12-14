#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""vLLM server contract for DFlash-family (DSpark, DFlash2) runs: every server is a single-GPU ``vllm serve`` of the
BF16 target with one token contract; speculative servers fix K=7 and per-request metrics are diagnostic-only."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    GB,
    KFD_ROOT,
    LABEL_OWNER,
    LABEL_RUN_ID,
    PORT_RANGE,
    PROC_ROOT,
    CommandError,
    CommandRunner,
    ForeignContainerError,
    HttpGet,
    Mount,
    ReadinessCheck,
    RunIdentity,
    container_logs,
    docker_run_argv,
    ensure_name_available,
    http_get,
    inspect_container,
    read_kfd_processes,
    read_kfd_topology,
    remove_container,
    run_command,
    validate_role,
    wait_ready,
)
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

#: Quark method name -> vLLM ``--speculative-config`` method. DFlash2 is vLLM's
#: ``dflash`` method with a ``DFlash2DraftModel`` export; there is no ``dflash2`` method.
SERVING_METHOD: Mapping[str, str] = {"dspark": "dspark", "dflash2": "dflash"}
#: Fixed K in v1 (DSpark block 7; DFlash2 block 8 = 1 + K).
NUM_SPECULATIVE_TOKENS = 7
#: Draft attention backend; ROCM_ATTN collapses DFlash drafts under batching.
DRAFT_ATTENTION_BACKEND = "TRITON_ATTN"
#: Target ``--max-model-len`` for generation and serving (independent of training length).
TARGET_MAX_MODEL_LEN = 16384
#: Non-thinking token contract shared by every server.
CHAT_TEMPLATE_KWARGS = '{"enable_thinking": false}'
TARGET_ATTENTION_BACKENDS: tuple[str, ...] = ("ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN", "TRITON_ATTN", "ROCM_AITER_FA")
_AITER_BACKENDS = frozenset({"ROCM_AITER_UNIFIED_ATTN", "ROCM_AITER_FA"})
# ROCM_AITER_FA is only selectable when VLLM_ROCM_USE_AITER=1.
_AITER_REQUIRED = frozenset({"ROCM_AITER_FA"})
DRAFT_SAMPLE_METHODS: tuple[str, ...] = ("greedy", "probabilistic")
#: ``timing``: measurement-grade (no per-request metrics); ``diagnostic``: adds them on speculative servers.
SERVER_MODES: tuple[str, ...] = ("timing", "diagnostic")
SERVER_KINDS: tuple[str, ...] = ("gen", "base", "spec", "ctrl")
#: Log line vLLM prints when Model Runner V2 is active (the DFlash family requires it).
V2_RUNNER_MARKER = "Using V2 Model Runner"
#: Log line vLLM prints when the draft cannot capture graphs (invalidates timing windows).
DRAFT_EAGER_MARKER = "running the draft eagerly"
#: Grace period of ``docker stop`` before a server container is killed.
STOP_TIMEOUT_S = 30
#: ``docker rm`` attempts after the stop: on a GPU container the daemon sometimes
#: fails the removal ("did not receive an exit event"), and a retry succeeds.
REMOVE_ATTEMPTS = 3
REMOVE_RETRY_DELAY_S = 5.0
#: A GPU is free for the next server once its KFD processes hold less than this.
#: A dying vLLM engine can keep most of the device for seconds after its container
#: is gone, and would then look like foreign load to the next GPU check.
VRAM_RELEASED_BYTES = 2 * GB
VRAM_RELEASE_TIMEOUT_S = 300.0
VRAM_POLL_S = 2.0


def role_kind(role: str) -> str:
    """``gen3`` -> ``gen``; ``spec``/``base``/``ctrl`` (optionally ``-suffix``) map to themselves."""
    validate_role(role)
    head = role.split("-", 1)[0]
    kind = "gen" if head.startswith("gen") else head
    if kind not in SERVER_KINDS:
        raise ValueError(f"role {role!r} is not a vLLM server role; expected one of gen<i>, base, spec, ctrl")
    return kind


def aiter_for_backend(backend: str | None) -> bool:
    return backend in _AITER_BACKENDS


@dataclass(frozen=True)
class DraftSpec:
    method: str
    model: str
    num_speculative_tokens: int = NUM_SPECULATIVE_TOKENS
    attention_backend: str = DRAFT_ATTENTION_BACKEND
    draft_sample_method: str = "greedy"

    def __post_init__(self) -> None:
        if self.method not in SERVING_METHOD.values():
            raise ValueError(f"vLLM speculative method must be one of {sorted(set(SERVING_METHOD.values()))}")
        if not os.path.isabs(self.model):
            raise ValueError(
                f"draft model must be the absolute container path of the mounted draft, got {self.model!r}"
            )
        if self.num_speculative_tokens < 1:
            raise ValueError("num_speculative_tokens must be >= 1")
        if self.attention_backend != DRAFT_ATTENTION_BACKEND:
            raise ValueError(
                f"the draft attention backend is fixed to {DRAFT_ATTENTION_BACKEND}; got {self.attention_backend!r}"
            )
        if self.draft_sample_method not in DRAFT_SAMPLE_METHODS:
            raise ValueError(f"draft_sample_method must be one of {DRAFT_SAMPLE_METHODS}")

    @classmethod
    def for_method(cls, method: str, model: str, **kwargs: Any) -> DraftSpec:
        """Build the spec for a Quark method name (``dspark`` or ``dflash2``)."""
        try:
            serving = SERVING_METHOD[method]
        except KeyError as error:
            raise ValueError(
                f"unknown DFlash-family method {method!r}; expected {' or '.join(SERVING_METHOD)}"
            ) from error
        return cls(method=serving, model=model, **kwargs)

    def to_json(self) -> str:
        return json.dumps(
            {
                "method": self.method,
                "model": self.model,
                "num_speculative_tokens": self.num_speculative_tokens,
                "attention_backend": self.attention_backend,
                "draft_sample_method": self.draft_sample_method,
            }
        )


@dataclass(frozen=True)
class ServerConfig:
    """One single-GPU vLLM server.

    :param role: container role, ``gen<i>``, ``base``, ``spec`` or ``ctrl``.
    :param port: host port (``--network=host``, bound on 127.0.0.1 only).
    :param gpu: host GPU index, exported as ``CUDA_VISIBLE_DEVICES``.
    :param served_name: run-unique ``--served-model-name``.
    :param model: target path inside the container (its host path, mounted at that same path).
    :param attention_backend: target ``--attention-backend``; ``None`` lets vLLM choose.
    :param aiter: ``VLLM_ROCM_USE_AITER``; ``None`` derives it from the backend.
    :param eager: add ``--enforce-eager`` (probes run eager first, then graph mode).
    :param mode: ``timing`` or ``diagnostic`` (per-request spec metrics, speculative servers only).
    :param speculative: draft settings; required for ``spec``/``ctrl``, forbidden otherwise.
    :param target_args: the target's own ``vllm serve`` flags (``TargetSpec.serve_args``).
    """

    role: str
    port: int
    gpu: int
    served_name: str
    model: str
    attention_backend: str | None = None
    aiter: bool | None = None
    eager: bool = False
    mode: str = "timing"
    speculative: DraftSpec | None = None
    max_model_len: int = TARGET_MAX_MODEL_LEN
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    kv_cache_memory_bytes: int | None = None
    host: str = "127.0.0.1"
    target_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        kind = role_kind(self.role)
        low, high = PORT_RANGE
        if not low <= self.port <= high:
            raise ValueError(f"server port {self.port} is outside the allocated range {low}-{high}")
        if self.gpu < 0:
            raise ValueError(f"gpu must be a host GPU index >= 0, got {self.gpu}")
        if not self.served_name.strip():
            raise ValueError("served_name must be non-empty")
        if not os.path.isabs(self.model):
            raise ValueError(
                f"target model must be the absolute container path of the mounted snapshot, got {self.model!r}"
            )
        if self.attention_backend is not None and self.attention_backend not in TARGET_ATTENTION_BACKENDS:
            raise ValueError(
                f"unknown target attention backend {self.attention_backend!r}; expected one of "
                f"{', '.join(TARGET_ATTENTION_BACKENDS)}"
            )
        if self.attention_backend in _AITER_REQUIRED and self.aiter is False:
            raise ValueError(f"{self.attention_backend} requires VLLM_ROCM_USE_AITER=1 (aiter=True)")
        if self.mode not in SERVER_MODES:
            raise ValueError(f"server mode must be one of {SERVER_MODES}, got {self.mode!r}")
        if kind in ("spec", "ctrl") and self.speculative is None:
            raise ValueError(f"role {self.role!r} needs a DraftSpec (speculative=...)")
        if kind in ("gen", "base") and self.speculative is not None:
            raise ValueError(f"role {self.role!r} is a target-only server; it must not carry a speculative config")
        if kind == "spec" and self.speculative is not None:
            if self.speculative.num_speculative_tokens != NUM_SPECULATIVE_TOKENS:
                raise ValueError(f"spec servers use K={NUM_SPECULATIVE_TOKENS}; controls may differ, spec may not")
        if self.host != "127.0.0.1":
            raise ValueError("servers bind 127.0.0.1 only; they are reached from the host network namespace")
        if any(not arg.startswith("--") for arg in self.target_args):
            raise ValueError(f"target_args must be vllm serve flags, got {list(self.target_args)}")
        for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens", "kv_cache_memory_bytes"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be >= 1 when set, got {value}")

    @property
    def kind(self) -> str:
        return role_kind(self.role)

    @property
    def use_aiter(self) -> bool:
        return aiter_for_backend(self.attention_backend) if self.aiter is None else self.aiter

    @property
    def per_request_metrics(self) -> bool:
        """Diagnostic speculative runs only: never baseline, never timing."""
        return self.mode == "diagnostic" and self.speculative is not None


def server_env(config: ServerConfig) -> dict[str, str]:
    """Container environment (``CUDA_VISIBLE_DEVICES`` is added by the docker layer)."""
    return {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ROCM_USE_AITER": "1" if config.use_aiter else "0",
        # Weights, tokenizer and drafts are local bind mounts; never let a hub
        # lookup substitute files for the pinned snapshot.
        "HF_HUB_OFFLINE": "1",
    }


def server_command(config: ServerConfig) -> list[str]:
    """Arguments after the image (entrypoint ``vllm``): ``serve <model> ...``."""
    args = [
        "serve",
        config.model,
        "--served-model-name",
        config.served_name,
        "--tensor-parallel-size",
        "1",
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--max-model-len",
        str(config.max_model_len),
        "--generation-config",
        "vllm",
        "--default-chat-template-kwargs",
        CHAT_TEMPLATE_KWARGS,
        "--no-enable-prefix-caching",
    ]
    if config.attention_backend:
        args += ["--attention-backend", config.attention_backend]
    if config.max_num_seqs is not None:
        args += ["--max-num-seqs", str(config.max_num_seqs)]
    if config.max_num_batched_tokens is not None:
        args += ["--max-num-batched-tokens", str(config.max_num_batched_tokens)]
    if config.kv_cache_memory_bytes is not None:
        args += ["--kv-cache-memory-bytes", str(config.kv_cache_memory_bytes)]
    if config.eager:
        args.append("--enforce-eager")
    args += list(config.target_args)
    if config.speculative is not None:
        args += ["--speculative-config", config.speculative.to_json()]
    if config.per_request_metrics:
        args += ["--per-request-spec-decode-metrics", "detailed"]
    return args


def server_mounts(config: ServerConfig, model_dir: str | os.PathLike[str], draft_dir: str | None) -> list[Mount]:
    """Read-only mounts: the target snapshot and, for speculative servers, the draft."""
    mounts = [Mount(str(Path(model_dir).resolve()), config.model)]
    if config.speculative is not None:
        if draft_dir is None:
            raise ValueError(f"role {config.role!r} needs the host draft directory (draft_dir=...)")
        mounts.append(Mount(str(Path(draft_dir).resolve()), config.speculative.model))
    elif draft_dir is not None:
        raise ValueError(f"role {config.role!r} serves no draft; do not pass draft_dir")
    return mounts


def server_docker_argv(
    config: ServerConfig,
    identity: RunIdentity,
    *,
    image: str,
    render_gid: int,
    model_dir: str | os.PathLike[str],
    draft_dir: str | None = None,
) -> list[str]:
    return docker_run_argv(
        identity,
        config.role,
        image,
        command=server_command(config),
        entrypoint="vllm",
        gpus=[config.gpu],
        render_gid=render_gid,
        mounts=server_mounts(config, model_dir, draft_dir),
        env=server_env(config),
    )


@dataclass(frozen=True)
class ServerHandle:
    config: ServerConfig
    container: str
    container_id: str
    image: str
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    draft_dir: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.config.port}"

    @property
    def endpoint(self) -> str:
        return f"{self.config.host}:{self.config.port}"

    def readiness(self, identity: RunIdentity) -> ReadinessCheck:
        return ReadinessCheck(
            identity=identity,
            role=self.config.role,
            container=self.container,
            port=self.config.port,
            served_name=self.config.served_name,
            root=self.config.model,
            host=self.config.host,
            max_model_len=self.config.max_model_len,
        )

    def describe(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "role": cfg.role,
            "container": self.container,
            "image": self.image,
            "gpu": cfg.gpu,
            "port": cfg.port,
            "served_name": cfg.served_name,
            "attention_backend": cfg.attention_backend,
            "vllm_rocm_use_aiter": cfg.use_aiter,
            "eager": cfg.eager,
            "mode": cfg.mode,
            "per_request_spec_decode_metrics": cfg.per_request_metrics,
            "speculative_config": None if cfg.speculative is None else json.loads(cfg.speculative.to_json()),
            "env": dict(self.env),
            "argv": list(self.argv),
        }


def launch_server(
    config: ServerConfig,
    identity: RunIdentity,
    *,
    image: str,
    render_gid: int,
    model_dir: str | os.PathLike[str],
    draft_dir: str | None = None,
    runner: CommandRunner = run_command,
) -> ServerHandle:
    """Start ``config`` detached; a stale container of this run is replaced, a foreign one raises
    ``ForeignContainerError``."""
    name = identity.container_name(config.role)
    ensure_name_available(name, identity, runner=runner)
    argv = server_docker_argv(
        config, identity, image=image, render_gid=render_gid, model_dir=model_dir, draft_dir=draft_dir
    )
    result = runner(argv).check(f"launching {name}")
    container_id = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else name
    logger.info(
        "launched %s on GPU %d port %d (backend=%s aiter=%d eager=%s mode=%s%s)",
        name,
        config.gpu,
        config.port,
        config.attention_backend or "default",
        int(config.use_aiter),
        config.eager,
        config.mode,
        ""
        if config.speculative is None
        else f" spec={config.speculative.method}/K{config.speculative.num_speculative_tokens}",
    )
    return ServerHandle(
        config=config,
        container=name,
        container_id=container_id,
        image=image,
        argv=tuple(argv),
        env=server_env(config),
        draft_dir=None if draft_dir is None else str(Path(draft_dir).resolve()),
    )


def wait_server_ready(
    handle: ServerHandle,
    identity: RunIdentity,
    *,
    runner: CommandRunner = run_command,
    http: HttpGet = http_get,
    timeout_s: float = 1800.0,
    poll_s: float = 5.0,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> float:
    """Wait until the server is provably ours and ready (see
    :func:`~quark.experimental.speculative_decoding.dflash_family.docker_ops.wait_ready`)."""
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    if sleep is not None:
        kwargs["sleep"] = sleep
    return wait_ready(
        handle.readiness(identity), runner=runner, http=http, timeout_s=timeout_s, poll_s=poll_s, **kwargs
    )


def check_server_log(handle: ServerHandle, log_text: str) -> list[str]:
    """Problems visible in a server log (empty means clean): Model Runner V2 is required, and graph mode must not fall
    back to eager."""
    problems = []
    if V2_RUNNER_MARKER not in log_text:
        problems.append(f"{handle.container}: log lacks {V2_RUNNER_MARKER!r} (the DFlash family needs Model Runner V2)")
    if handle.config.speculative is not None and not handle.config.eager and DRAFT_EAGER_MARKER in log_text:
        problems.append(f"{handle.container}: draft fell back to eager execution ({DRAFT_EAGER_MARKER!r})")
    return problems


#: vLLM start-up log lines that carry the memory figures.
_MEMORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("weights_gib", re.compile(r"Model loading took ([0-9.]+) GiB memory")),
    ("kv_cache_gib", re.compile(r"Available KV cache memory: ([0-9.]+) GiB")),
    ("kv_cache_tokens", re.compile(r"GPU KV cache size: ([0-9,]+) tokens")),
    ("max_concurrency", re.compile(r"Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x")),
    ("graph_pool_gib", re.compile(r"CUDA graph pool memory: ([0-9.]+) GiB \(actual\)")),
)


def server_memory(log_text: str) -> dict[str, float]:
    """Weights, KV pool, capacity and graph-pool figures from a server log (last occurrence wins; missing lines stay
    absent)."""
    memory: dict[str, float] = {}
    for key, pattern in _MEMORY_PATTERNS:
        matches = pattern.findall(log_text)
        if matches:
            memory[key] = float(matches[-1].replace(",", ""))
    return memory


def server_logs(handle: ServerHandle, *, runner: CommandRunner = run_command, tail: int | None = None) -> str:
    return container_logs(handle.container_id or handle.container, runner=runner, tail=tail)


def stop_server(
    handle: ServerHandle,
    identity: RunIdentity,
    *,
    runner: CommandRunner = run_command,
    log_path: str | os.PathLike[str] | None = None,
    stop_timeout_s: int = STOP_TIMEOUT_S,
    remove_attempts: int = REMOVE_ATTEMPTS,
    retry_delay_s: float = REMOVE_RETRY_DELAY_S,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Save the server log, stop the container gracefully and remove it, only after its labels matched; ``False`` if it
    is gone."""
    if log_path is not None:
        out = Path(log_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(server_logs(handle, runner=runner), encoding="utf-8")
        out.with_suffix(".cmd.json").write_text(json.dumps(handle.describe(), indent=2) + "\n", encoding="utf-8")
    state = inspect_container(handle.container_id or handle.container, runner=runner)
    if state is None:
        return False
    if not identity.owns(state.labels):
        raise ForeignContainerError(
            f"refusing to stop container {state.name!r}: labels {LABEL_OWNER}={state.labels.get(LABEL_OWNER)!r} "
            f"{LABEL_RUN_ID}={state.labels.get(LABEL_RUN_ID)!r} do not match this run ({identity.user!r}, "
            f"{identity.run_id!r})"
        )
    if state.running:
        stopped = runner(["docker", "stop", "-t", str(int(stop_timeout_s)), state.id], timeout=stop_timeout_s + 60)
        if not stopped.ok:
            logger.warning(
                "docker stop %s failed (exit %d: %s); removing it forcibly",
                state.name,
                stopped.returncode,
                (stopped.stderr or stopped.stdout).strip()[-300:],
            )
    for attempt in range(1, max(1, remove_attempts) + 1):
        try:
            return remove_container(state.id, identity, runner=runner)
        except CommandError as error:
            if attempt >= remove_attempts:
                raise
            logger.warning("removing %s failed (attempt %d): %s; retrying", state.name, attempt, error)
            sleep(retry_delay_s)
    return False  # pragma: no cover - the loop returns or raises


_HEX_ID = re.compile(r"[0-9a-f]{12,64}")


class VramNotReleasedError(RuntimeError):
    """A GPU still holds VRAM after its server was removed; the next server must not start there."""


def container_kfd_pids(container_id: str, *, kfd_root: Path = KFD_ROOT, proc_root: Path = PROC_ROOT) -> set[int]:
    """KFD processes that belong to ``container_id`` (matched by its full id in ``/proc/<pid>/cgroup``)."""
    pids: set[int] = set()
    if len(container_id) < 12:
        return pids
    try:
        entries = [entry for entry in (kfd_root / "proc").iterdir() if entry.name.isdigit()]
    except OSError:
        return pids
    for entry in entries:
        try:
            cgroup = (proc_root / entry.name / "cgroup").read_text(encoding="utf-8")
        except OSError:
            continue
        if container_id in cgroup:
            pids.add(int(entry.name))
    return pids


def exited_kfd_pids(*, kfd_root: Path = KFD_ROOT, proc_root: Path = PROC_ROOT) -> set[int]:
    """KFD processes whose ``/proc/<pid>`` is gone but whose VRAM the driver has not freed yet (the tail of a stopped
    server)."""
    try:
        entries = [entry for entry in (kfd_root / "proc").iterdir() if entry.name.isdigit()]
    except OSError:
        return set()
    return {int(entry.name) for entry in entries if not (proc_root / entry.name).exists()}


def gpu_vram_bytes(
    gpus: Iterable[int],
    *,
    kfd_root: Path = KFD_ROOT,
    proc_root: Path = PROC_ROOT,
    pids: Collection[int] | None = None,
) -> dict[int, int] | None:
    """VRAM KFD processes hold on each of ``gpus`` (only ``pids`` when given); ``None`` without a KFD driver."""
    try:
        nodes = read_kfd_topology(kfd_root)
    except FileNotFoundError:
        return None
    processes = read_kfd_processes(nodes, kfd_root=kfd_root, proc_root=proc_root)
    if pids is not None:
        processes = [proc for proc in processes if proc.pid in pids]
    return {int(gpu): sum(proc.vram.get(int(gpu), 0) for proc in processes) for gpu in gpus}


def wait_vram_released(
    gpus: Iterable[int],
    *,
    container_id: str | None = None,
    threshold_bytes: int = VRAM_RELEASED_BYTES,
    timeout_s: float = VRAM_RELEASE_TIMEOUT_S,
    poll_s: float = VRAM_POLL_S,
    kfd_root: Path = KFD_ROOT,
    proc_root: Path = PROC_ROOT,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[int, int]:
    """Block until each GPU holds less than ``threshold_bytes`` of VRAM from this container or exited processes.
    Foreign load is left to the next GPU check; nothing is killed. Raises ``VramNotReleasedError`` after
    ``timeout_s``."""
    wanted = sorted({int(gpu) for gpu in gpus})
    if container_id is not None and not _HEX_ID.fullmatch(container_id):
        container_id = None  # a name, not an id: count every process (the conservative wait)
    start = clock()
    while True:
        pids = (
            None
            if container_id is None
            else container_kfd_pids(container_id, kfd_root=kfd_root, proc_root=proc_root)
            | exited_kfd_pids(kfd_root=kfd_root, proc_root=proc_root)
        )
        used = gpu_vram_bytes(wanted, kfd_root=kfd_root, proc_root=proc_root, pids=pids)
        if used is None:
            logger.warning("no KFD driver at %s; cannot confirm that GPUs %s released their VRAM", kfd_root, wanted)
            return {}
        busy = {gpu: value for gpu, value in used.items() if value >= threshold_bytes}
        if not busy:
            return used
        if clock() - start >= timeout_s:
            detail = ", ".join(f"GPU {gpu}: {value / GB:.1f} GB" for gpu, value in sorted(busy.items()))
            owner = "" if container_id is None else f" by the processes of container {container_id[:12]}"
            raise VramNotReleasedError(
                f"{detail} still in use{owner} {timeout_s:.0f}s after the server stopped (threshold "
                f"{threshold_bytes / GB:.0f} GB); not starting another server there. Nothing was killed."
            )
        sleep(poll_s)
