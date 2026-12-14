#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared subprocess and cache preparation for model evaluation."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import signal
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

from .preparation import DEADLINE_ENV, STATUS_ENV, read_preparation_status

_PROCESS_GROUP_TERMINATION_GRACE_S = 10
_MAX_MODEL_STARTUP_TIMEOUT_S = 3600
_ESTIMATED_CHECKPOINT_READ_BYTES_PER_SECOND = 256 * 1024**2
_MODEL_STARTUP_BUFFER_S = 300
logger = logging.getLogger(__name__)


class EvaluationTimeout(subprocess.TimeoutExpired):
    """Subprocess timeout identifying the exhausted evaluation phase."""

    def __init__(self, command: list[str], timeout: float, phase: str, elapsed: float, reason: str = "", **kwargs: str):
        self.phase = phase
        self.elapsed = elapsed
        self.reason = reason
        super().__init__(command, timeout, **kwargs)

    def __str__(self) -> str:
        detail = f": {self.reason}" if self.reason else ""
        return f"{self.phase} timed out: elapsed={self.elapsed:.1f}s, budget={self.timeout}s{detail}"


class PreparationFailure(RuntimeError):
    """Preparation failed before evaluation, with subprocess output preserved."""

    phase = "preparation"

    def __init__(self, reason: str, *, timed_out: bool = False):
        super().__init__(reason)
        self.timed_out = timed_out
        self.elapsed = 0.0
        self.stdout = ""
        self.stderr = ""


def subprocess_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return str(value)


def model_startup_timeout_s(model_dir: str, *, minimum_s: int, unknown_s: int | None = None) -> int:
    """Scale model startup time for large sharded checkpoints."""
    checkpoint = Path(model_dir)
    try:
        shards = list(checkpoint.glob("*.safetensors"))
        index_path = checkpoint / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text())
            expected = set(index["weight_map"].values())
            total_bytes = (
                sum((checkpoint / name).stat().st_size for name in expected)
                if expected and all((checkpoint / name).is_file() for name in expected)
                else index["metadata"]["total_size"]
            )
        else:
            counts = {int(path.stem.rsplit("-of-", 1)[1]) for path in shards if "-of-" in path.stem}
            total_bytes = sum(path.stat().st_size for path in shards) if not counts or counts == {len(shards)} else 0
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        total_bytes = 0
    if type(total_bytes) is not int or total_bytes <= 0:
        if unknown_s is not None:
            logger.warning(
                "Checkpoint size is unknown or incomplete for %s; using conservative startup budget", model_dir
            )
        return minimum_s if unknown_s is None else unknown_s
    estimated_seconds = math.ceil(total_bytes / _ESTIMATED_CHECKPOINT_READ_BYTES_PER_SECOND) + _MODEL_STARTUP_BUFFER_S
    return min(
        _MAX_MODEL_STARTUP_TIMEOUT_S,
        max(minimum_s, estimated_seconds),
    )


def preparation_timeout_s(
    env: dict[str, str], model_dir: str, *, engine_options: dict[str, Any] | None = None
) -> float:
    """Validate an explicit budget, or estimate startup from local model evidence."""
    raw = env.get("QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S")
    if raw is not None:
        try:
            value = float(raw)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S must be finite positive seconds, got {raw!r}")
        return value
    checkpoint = Path(model_dir).expanduser()
    if not checkpoint.is_dir() and not checkpoint.is_absolute():
        from huggingface_hub import snapshot_download

        options = engine_options or {}
        cache_dir = options.get("download_dir") or env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
        if not cache_dir and "HF_HOME" in env:
            cache_dir = str(Path(env["HF_HOME"]) / "hub")
        if not cache_dir and "XDG_CACHE_HOME" in env:
            cache_dir = str(Path(env["XDG_CACHE_HOME"]) / "huggingface" / "hub")
        with suppress(OSError, ValueError):
            checkpoint = Path(
                snapshot_download(
                    model_dir, revision=options.get("revision"), cache_dir=cache_dir, local_files_only=True
                )
            )
    return model_startup_timeout_s(str(checkpoint), minimum_s=600, unknown_s=_MAX_MODEL_STARTUP_TIMEOUT_S) + 1800


def _remove_stale_aiter_jit_locks(env: dict[str, str]) -> list[str]:
    """Remove session-local AITER baton files left by a terminated process group."""
    jit_dir = env.get("AITER_JIT_DIR")
    if not jit_dir:
        return []

    build_dir = Path(jit_dir) / "build"
    candidates = {
        *build_dir.glob("lock_*"),
        *build_dir.glob("*/build/lock"),
    }
    removed: list[str] = []
    for path in sorted(candidates):
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            continue
        removed.append(str(path))
    return removed


@contextmanager
def aiter_cache_lease(env: dict[str, str]) -> Iterator[None]:
    """Clean only a previously managed cache while holding its exclusive lease."""
    jit_dir = env.get("AITER_JIT_DIR")
    if not jit_dir:
        yield
        return
    import fcntl

    root = Path(jit_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".quant-perf-lease").open("a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Concurrent workers use a private cache, so a later owner cannot
            # mistake their ongoing compilation for stale locks.
            with tempfile.TemporaryDirectory(prefix="concurrent-", dir=root) as isolated:
                env["AITER_JIT_DIR"] = isolated
                try:
                    yield
                finally:
                    env["AITER_JIT_DIR"] = jit_dir
            return
        try:
            lease.seek(0)
            marker = lease.read()
            # Older append-mode leases may contain repeated complete markers.
            if marker and marker == "managed" * (len(marker) // len("managed")):
                _remove_stale_aiter_jit_locks(env)
            lease.seek(0)
            lease.truncate()
            lease.write("managed")
            lease.flush()
            yield
        finally:
            fcntl.flock(lease, fcntl.LOCK_UN)


def run_isolated_subprocess(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
    capture_output: bool = True,
    output_path: Path | None = None,
    preparation_timeout: float | None = None,
    preparation_status_path: Path | None = None,
    timeout_includes_preparation: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` in its own process group, which is terminated when the budget runs out.

    With ``output_path``, stdout and stderr go to that file instead of pipes, so a process
    the command leaves running cannot hold the call open.
    """
    with aiter_cache_lease(env or {}):
        return _run_isolated_subprocess(
            command,
            timeout=timeout,
            env=env,
            cwd=cwd,
            capture_output=capture_output,
            output_path=output_path,
            preparation_timeout=preparation_timeout,
            preparation_status_path=preparation_status_path,
            timeout_includes_preparation=timeout_includes_preparation,
        )


def _run_isolated_subprocess(
    command: list[str],
    *,
    timeout: float,
    env: dict[str, str] | None,
    cwd: str | Path | None,
    capture_output: bool,
    output_path: Path | None,
    preparation_timeout: float | None,
    preparation_status_path: Path | None,
    timeout_includes_preparation: bool,
) -> subprocess.CompletedProcess[str]:
    """Run with preparation either preceding or included in the execution budget."""
    started = time.monotonic()
    total_deadline = started + timeout
    phase = "preparation" if preparation_timeout is not None else "execution"
    budget = preparation_timeout if preparation_timeout is not None else timeout
    deadline = started + budget
    if preparation_timeout is not None:
        if not math.isfinite(preparation_timeout) or preparation_timeout <= 0 or preparation_status_path is None:
            raise ValueError("preparation requires a finite positive timeout and a preparation_status_path")
        if preparation_status_path.exists():
            raise ValueError(f"preparation notification already exists: {preparation_status_path}")
        if timeout_includes_preparation:
            budget = min(preparation_timeout, timeout)
            deadline = started + budget
        env = {
            **(os.environ if env is None else env),
            DEADLINE_ENV: str(deadline),
            STATUS_ENV: str(preparation_status_path),
            "VLLM_ENGINE_READY_TIMEOUT_S": str(math.ceil(budget)),
        }
    pipe = subprocess.PIPE if capture_output else None
    with open(output_path, "w", encoding="utf-8") if output_path is not None else nullcontext() as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=pipe if output is None else output,
            stderr=pipe if output is None else subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def observe_preparation() -> None:
        nonlocal phase, budget, started, deadline
        if phase != "preparation" or preparation_status_path is None:
            return
        try:
            notification = read_preparation_status(preparation_status_path)
        except (OSError, ValueError) as error:
            raise PreparationFailure(str(error)) from error
        if notification is None:
            return
        if notification["status"] == "failed":
            if notification.get("failure_kind") != "timeout":
                # Let the worker persist its error before process-group cleanup.
                with suppress(subprocess.TimeoutExpired):
                    process.communicate(timeout=max(0.0, min(60.0, deadline - time.monotonic())))
            raise PreparationFailure(
                str(notification.get("reason") or "preparation failed"),
                timed_out=notification.get("failure_kind") == "timeout",
            )
        completed = float(notification["completed_at"])
        if not started <= completed <= time.monotonic():
            raise PreparationFailure("invalid preparation completion time")
        if completed > deadline:
            raise PreparationFailure("preparation completed after its deadline", timed_out=True)
        phase, started = "evaluation", completed
        budget = total_deadline - completed if timeout_includes_preparation else timeout
        deadline = completed + budget

    try:
        if preparation_timeout is None:
            stdout, stderr = process.communicate(timeout=timeout)
        else:
            while True:
                observe_preparation()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, budget)
                try:
                    stdout, stderr = process.communicate(
                        timeout=min(5.0, remaining) if phase == "preparation" else remaining,
                    )
                    observe_preparation()
                    break
                except subprocess.TimeoutExpired:
                    # Recheck the atomic notification before declaring timeout.
                    continue
    except BaseException as error:
        elapsed = time.monotonic() - started
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=_PROCESS_GROUP_TERMINATION_GRACE_S)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        if isinstance(error, PreparationFailure):
            error.elapsed = elapsed
            error.stdout, error.stderr = stdout or "", stderr or ""
            if not error.timed_out:
                raise
        elif not isinstance(error, subprocess.TimeoutExpired):
            raise
        raise EvaluationTimeout(
            command,
            budget,
            phase,
            elapsed,
            reason=str(error) if isinstance(error, PreparationFailure) else "",
            output=stdout or "",
            stderr=stderr or "",
        ) from error
    return subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout or "",
        stderr or "",
    )


def _cache_source_facts(env: dict[str, str]) -> dict[str, str]:
    """Bind imported source revisions, including an in-progress repair diff."""
    source_facts = {}
    for entry in env.get("PYTHONPATH", "").split(os.pathsep):
        if not entry:
            continue
        result = subprocess.run(["git", "-C", entry, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        source_facts[entry] = result.stdout.strip() if result.returncode == 0 else "installed"
        if result.returncode == 0:
            diff = subprocess.run(
                ["git", "-C", entry, "diff", "HEAD", "--"], capture_output=True, text=True, timeout=10
            )
            source_facts[entry] += ":" + hashlib.sha256(diff.stdout.encode()).hexdigest()
    return source_facts


def configure_vllm_cache_env(env: dict[str, str], model_dir: str) -> str:
    """Isolate compile artifacts by checkpoint, selected sources, and runtime settings."""
    config_path = Path(model_dir) / "config.json"
    try:
        config = json.loads(config_path.read_text())
        payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    except (OSError, ValueError, TypeError):
        payload = str(Path(model_dir).resolve())
    from quark.experimental.torch.quant_perf.runtime.recovery import _runtime_env_fingerprint

    runtime = _runtime_env_fingerprint(env)
    runtime["gpu_arch"] = env.get("QUARK_QUANT_PERF_GPU_ARCH", "")
    payload = json.dumps([payload, _cache_source_facts(env), runtime], sort_keys=True)
    fingerprint = hashlib.sha256(payload.encode()).hexdigest()[:16]
    cache_base = Path(
        env.get(
            "QUARK_QUANT_PERF_VLLM_CACHE_BASE",
            "/tmp/quark_quant_perf_vllm_cache",
        )
    )
    cache_root = str(cache_base / fingerprint)
    env["VLLM_CACHE_ROOT"] = cache_root
    return cache_root
