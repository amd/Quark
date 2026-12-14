#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Lightweight environment probes: GPUs via ``rocm-smi``, package versions, and agent (CLI) health.

Nothing here touches a GPU: free memory comes from ``rocm-smi``, never from ``torch.cuda``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

_GIB = 1024**3
_CACHE_SECONDS = 2.0
_cache: tuple[float, list[GpuInfo], str | None] | None = None


@dataclass
class GpuInfo:
    index: int
    gfx: str
    total_bytes: int
    used_bytes: int
    utilization: float | None

    @property
    def free_bytes(self) -> int:
        return max(self.total_bytes - self.used_bytes, 0)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "free_bytes": self.free_bytes}


def parse_rocm_smi_json(text: str) -> list[GpuInfo]:
    """Parse ``rocm-smi --showmeminfo vram --showuse --showproductname --json`` output."""
    data = json.loads(text)
    gpus = []
    for key, card in data.items():
        if not key.startswith("card"):
            continue
        try:
            util_raw = card.get("GPU use (%)")
            gpus.append(
                GpuInfo(
                    index=int(key[4:]),
                    gfx=str(card.get("GFX Version", "unknown")),
                    total_bytes=int(card["VRAM Total Memory (B)"]),
                    used_bytes=int(card["VRAM Total Used Memory (B)"]),
                    utilization=float(util_raw) if util_raw not in (None, "N/A") else None,
                )
            )
        except (KeyError, ValueError):
            continue
    return sorted(gpus, key=lambda g: g.index)


def query_gpus(*, use_cache: bool = True) -> tuple[list[GpuInfo], str | None]:
    """Return ``(gpus, error)``. Results are cached briefly because rocm-smi is slow."""
    global _cache
    now = time.monotonic()
    if use_cache and _cache is not None and now - _cache[0] < _CACHE_SECONDS:
        return _cache[1], _cache[2]
    gpus: list[GpuInfo] = []
    error: str | None = None
    if shutil.which("rocm-smi") is None:
        error = "rocm-smi not found; GPU information unavailable"
    else:
        try:
            proc = subprocess.run(
                ["rocm-smi", "--showmeminfo", "vram", "--showuse", "--showproductname", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            gpus = parse_rocm_smi_json(proc.stdout)
            if not gpus:
                error = f"rocm-smi returned no GPUs (exit {proc.returncode})"
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
            error = f"rocm-smi failed: {exc}"
    _cache = (now, gpus, error)
    return gpus, error


def detect_hardware(gpus: list[GpuInfo]) -> str | None:
    """Map the first GPU to a quark-quant-perf ``--gpu-type`` (gfx942/192 GB: mi300x, gfx942/256 GB: mi325x,
    gfx950: mi355x; MI350X and MI355X are not distinguishable here)."""
    if not gpus:
        return None
    gpu = gpus[0]
    if gpu.gfx.startswith("gfx950"):
        return "mi355x"
    if gpu.gfx.startswith("gfx942"):
        return "mi325x" if gpu.total_bytes >= 240 * _GIB else "mi300x"
    return None


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in ("amd-quark", "vllm", "torch", "transformers", "claude-agent-sdk"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# --- Agent (claude CLI) health -------------------------------------------------------------------

_AGENT_CACHE_SECONDS = 60.0
_agent_cache: dict[str, tuple[float, dict[str, Any]]] = {}
# The agent loads only the repository's settings (no user-level permissions, hooks or apiKeyHelper).
AGENT_SETTING_SOURCES: list[Literal["user", "project", "local"]] = ["project"]


def find_claude_cli() -> str | None:
    """Resolve the CLI the way claude-agent-sdk does: its bundled binary first, then PATH."""
    try:
        import claude_agent_sdk
    except ImportError:
        return None
    bundled = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"
    if bundled.is_file():
        return str(bundled)
    return shutil.which("claude")


def agent_cli_env(cwd: Path) -> dict[str, str]:
    """The environment claude-agent-sdk gives the CLI (``SubprocessCLITransport``), without per-run variables."""
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    return {**env, "CLAUDE_CODE_ENTRYPOINT": "sdk-py", "PWD": str(cwd)}


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, capture_output=True, text=True, timeout=30, check=False, cwd=cwd, env=agent_cli_env(cwd)
    )


def agent_health(*, cwd: Path, use_cache: bool = True) -> dict[str, Any]:
    """Report whether an agent session can start: SDK importable, CLI found, logged in.

    Authentication is checked in the agent's own context (working directory, environment and
    ``--setting-sources``), so credentials from settings the agent does not load count as missing.
    """
    now = time.monotonic()
    cached = _agent_cache.get(str(cwd))
    if use_cache and cached is not None and now - cached[0] < _AGENT_CACHE_SECONDS:
        return cached[1]
    health: dict[str, Any] = {
        "ok": False,
        "sdk_version": None,
        "cli": None,
        "cli_version": None,
        "auth": None,
        "error": None,
    }
    try:
        health["sdk_version"] = metadata.version("claude-agent-sdk")
    except metadata.PackageNotFoundError:
        health["error"] = "claude-agent-sdk is not installed (pip install claude-agent-sdk)"
    cli = find_claude_cli()
    health["cli"] = cli
    if health["error"] is None and cli is None:
        health["error"] = "Claude Code CLI not found"
    if health["error"] is None and cli is not None:
        try:
            version = _run_cli([cli, "--version"], cwd)
            health["cli_version"] = version.stdout.strip().split(" ")[0] or None
            status = _run_cli([cli, "--setting-sources=" + ",".join(AGENT_SETTING_SOURCES), "auth", "status"], cwd)
            auth = json.loads(status.stdout) if status.stdout.strip().startswith("{") else {}
            health["auth"] = {k: auth.get(k) for k in ("loggedIn", "authMethod", "apiProvider")}
            if not auth.get("loggedIn"):
                health["error"] = (
                    "Claude Code is not authenticated for the agent, which loads only project settings "
                    f"({', '.join(AGENT_SETTING_SOURCES)}): run `claude auth login`, set ANTHROPIC_API_KEY, or move "
                    f"a user-level apiKeyHelper into {cwd / '.claude' / 'settings.json'}"
                )
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            health["error"] = f"cannot run the Claude Code CLI: {exc}"
    health["ok"] = health["error"] is None
    _agent_cache[str(cwd)] = (now, health)
    return health
