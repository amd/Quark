#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GEAK end-to-end mode: hand the whole serving stack to GEAK's e2e_workflow.

GEAK's ``interface/run_e2e.py`` serves the model itself, profiles it, optimizes the
kernels it selects with the kernel layer, and returns a reversible import overlay plus
the serving config it validated. Quant-Perf seeds it with the engine flags, environment
and managed source worktrees its own measurements use, then turns the overlay into a
runtime candidate, and kernel rewrites GEAK validated but never integrated into source
patches, so its accuracy gate and throughput retention make the final call.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.evaluation.throughput import num_prompts_for
from quark.experimental.torch.quant_perf.llm.usage import Invocation
from quark.experimental.torch.quant_perf.llm.usage_adapters import GEAK_E2E_ADAPTER
from quark.experimental.torch.quant_perf.perfopt.kernel_workflow import parse_director_validation, prepare_kernel_patch
from quark.experimental.torch.quant_perf.runtime.backends import OVERLAY_PYTHONPATH_ENV
from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.session.spec import Spec

logger = logging.getLogger(__name__)

PHASE = "geak_e2e"
# GEAK's vLLM adapter pins devices from gpu_ids and prefixes its overlay to the
# inherited PYTHONPATH, so these never ride accepted_env.
_DEVICE_ENV = frozenset({"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"})
_GEAK_OWNED_ENV = frozenset({"PYTHONPATH", *_DEVICE_ENV})
_TERMINAL_STATUSES = frozenset({"ok", "no_gain"})
# run_e2e.py stops itself at its budget and then flushes result.json from disk.
_FLUSH_GRACE_S = 1800.0
_TERMINATE_GRACE_S = 120.0


def serving_launch(spec: Spec, quant_ckpt_dir: str) -> tuple[list[str], dict[str, str]]:
    """Engine flags and full environment of the vLLM server Quant-Perf profiles with."""
    from quark.experimental.torch.quant_perf.landing.vllm_adapter import vllm_server_launch

    _, env, flags = vllm_server_launch(
        quant_ckpt_dir,
        spec.tp,
        spec.server_port,
        spec.requested_vllm_kv_cache_dtype,
        extra_args=spec.vllm_passthrough_args,
        gpu_id=spec.gpu_id,
        python_exe=spec.runtime_python,
        runtime_env=spec.runtime_env,
        host=spec.server_host,
        engine_defaults={
            "gpu_memory_utilization": spec.vllm_gpu_memory_utilization,
            "max_model_len": spec.isl + spec.osl + 256,
            "max_num_seqs": spec.bench_concurrency,
            "enable_prefix_caching": False,
        },
    )
    return flags, env


def check_serving_parallelism(spec: Spec) -> None:
    """GEAK's run_e2e.py serves on the first ``tp`` of its GPU ids, so the engine must fit on them."""
    resources = get_backend(spec.framework).resources(spec)
    if resources["local_gpu_count"] != resources["tensor_parallel_size"]:
        raise ValueError(
            "geak_mode='e2e' supports tensor parallelism only: GEAK serves on "
            f"{resources['tensor_parallel_size']} GPU(s), but pipeline_parallel_size="
            f"{resources['pipeline_parallel_size']} and data_parallel_size="
            f"{resources['data_parallel_size']} need {resources['local_gpu_count']}"
        )


def _env_assignments(env: dict[str, str]) -> str:
    """``KEY=VALUE`` pairs as GEAK's adapters expand them: split on whitespace, unquoted."""
    blocked = sorted(key for key, value in env.items() if any(char.isspace() for char in value))
    if blocked:
        raise ValueError(f"GEAK e2e cannot pass environment values containing whitespace: {', '.join(blocked)}")
    return " ".join(f"{key}={value}" for key, value in sorted(env.items()))


def _parse_env_assignments(text: str) -> dict[str, str]:
    env = {}
    for token in str(text or "").split():
        key, sep, value = token.partition("=")
        if sep and key:
            env[key] = value
    return env


def build_handoff(
    spec: Spec,
    quant_ckpt_dir: str,
    exp_root: Path,
    *,
    anchor_tps: float | None = None,
    launch: tuple[list[str], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """The ``handoff.json`` that makes GEAK's baseline the engine Quant-Perf measures."""
    check_serving_parallelism(spec)
    flags, server_env = launch or serving_launch(spec, quant_ckpt_dir)
    env = {
        key: value for key, value in server_env.items() if key not in _GEAK_OWNED_ENV and os.environ.get(key) != value
    }
    blocked = [flag for flag in flags if any(char.isspace() for char in flag)]
    if blocked:
        raise ValueError(f"GEAK e2e cannot pass engine flags containing whitespace: {blocked}")
    handoff: dict[str, Any] = {
        "schema_version": 2,
        "model_path": quant_ckpt_dir,
        "framework": spec.framework,
        "gpu_type": spec.gpu_type,
        "tp": spec.tp,
        "gpu_ids": ",".join(str(spec.gpu_id + index) for index in range(spec.tp)),
        "workload": {"isl": spec.isl, "osl": spec.osl, "conc": spec.bench_concurrency},
        "accepted_flags": " ".join(flags),
        "accepted_env": _env_assignments(env),
        "mem_fraction": spec.vllm_gpu_memory_utilization,
        "exp_root": str(exp_root),
        "bench_client": "native",
        "bench_protocol": {
            "random_range_ratio": 0,
            "num_prompts": num_prompts_for(spec.bench_concurrency, spec.isl, spec.osl),
            "seed": 0,
        },
    }
    if anchor_tps:
        # Quant-Perf measures offline generation, GEAK an online server: audit only.
        handoff["raw_baseline_tput"] = float(anchor_tps)
    return handoff


def _subprocess_env(spec: Spec, server_env: dict[str, str]) -> dict[str, str]:
    """GEAK runs inside the server's own environment, minus the device masks it sets per launch.

    accepted_env can only add variables; the server launch also removes some
    (for example AITER switches a checkpoint's MoE cannot use), so GEAK must
    not inherit them from the session process.
    """
    env = config.build_subprocess_env({key: value for key, value in server_env.items() if key not in _DEVICE_ENV})
    env["GEAK_E2E_TIMEOUT_S"] = str(int(spec.geak_e2e_timeout_s))
    env["GEAK_CLAUDE_MODEL"] = spec.geak_model
    claude = config.claude_bin()
    if claude:
        env["GEAK_CLAUDE_BIN"] = claude
    return env


def _read_result(path: Path) -> dict[str, Any] | None:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) else None


def run_geak_e2e(
    spec: Spec,
    quant_ckpt_dir: str,
    run_dir: str | Path,
    *,
    anchor_tps: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run GEAK's e2e_workflow once; return its ``result.json`` and the handoff it got.

    A terminal result from an earlier run with the same handoff is reused, so a
    resumed session does not repeat a multi-hour workflow.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    launch = serving_launch(spec, quant_ckpt_dir)
    handoff = build_handoff(spec, quant_ckpt_dir, run_dir / "geak", anchor_tps=anchor_tps, launch=launch)
    handoff_path = run_dir / "handoff.json"
    result_path = run_dir / "result.json"
    previous = _read_result(result_path)
    if previous is not None and previous.get("status") in _TERMINAL_STATUSES:
        try:
            if json.loads(handoff_path.read_text(encoding="utf-8")) == handoff:
                return previous, handoff
        except (OSError, ValueError):
            pass
    result_path.unlink(missing_ok=True)
    handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")

    runner = Path(config.geak_root()) / "interface" / "run_e2e.py"
    if not runner.is_file():
        return {"status": "error", "error_class": "runner_missing", "error": f"{runner} not found"}, handoff
    # run_e2e.py honors a pinned evaluation directory; GEAK's Workflow receipt naming it
    # identifies the Claude session whose usage this run owns.
    eval_dir = Path(handoff["exp_root"]) / f"e2e_{Path(quant_ckpt_dir).name}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    usage = Invocation(
        spec.session_dir,
        stage="perfopt",
        call_type="e2e_optimization",
        source="geak",
        model=spec.geak_model,
        adapter=GEAK_E2E_ADAPTER,
    )
    usage.bind_source(eval_dir=str(eval_dir))
    log_path = run_dir / "run_e2e.log"
    result = None
    overran = False
    try:
        with usage.track_native(), log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [sys.executable, str(runner), str(handoff_path), str(result_path)],
                env={**_subprocess_env(spec, launch[1]), "GEAK_EVAL_DIR": str(eval_dir)},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=spec.geak_e2e_timeout_s + _FLUSH_GRACE_S)
            except subprocess.TimeoutExpired:
                overran = True
                logger.warning("GEAK e2e overran its budget; asking run_e2e.py to flush its result")
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=_TERMINATE_GRACE_S)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        result = _read_result(result_path)
    finally:
        # No SDK stream reaches Quant-Perf, so a clean Workflow receipt is what makes usage complete.
        warnings = usage.refresh_native()
        finished = result is not None and result.get("status") in _TERMINAL_STATUSES
        usage.finish(
            "completed" if finished else "timed_out" if overran else "error", complete=not warnings, warnings=warnings
        )
    if result is None:
        return {
            "status": "error",
            "error_class": "no_result",
            "error": f"run_e2e.py exited {proc.returncode} without a result; see {log_path}",
        }, handoff
    return result, handoff


def _overlay_dir(path: str) -> str:
    """The importable overlay at ``path``, which names the overlay or the Finalize directory holding it."""
    if not path:
        return ""
    for candidate in (Path(path), Path(path) / "overlay"):
        if (candidate / "sitecustomize.py").is_file():
            return str(candidate.resolve())
    return ""


def _integrate_records(eval_dir: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """GEAK's integrate gate decisions, oldest first.

    GEAK files a decision under the candidate's overlay and copies it under the kernel's.
    """
    if not eval_dir:
        return []
    paths = sorted(
        Path(eval_dir).glob("overlay/*/integrate_result*.json"), key=lambda path: (path.stat().st_mtime, str(path))
    )
    records, seen = [], set()
    for path in paths:
        entry = _read_result(path)
        if entry is None:
            continue
        decision = json.dumps(
            [entry.get(key) for key in ("short_name", "cand_tag", "gate", "e2e_delta_pct", "accepted_overlay")],
            default=str,
        )
        if decision not in seen:
            seen.add(decision)
            records.append((path, entry))
    return records


def accepted_integrations(eval_dir: str | Path) -> list[dict[str, Any]]:
    """Overlays GEAK's integrate gate accepted after a complete A/B, oldest first.

    Each accepted overlay carries every change accepted before it, so the last one is the
    run's accepted state even when the run stopped before Finalize.
    """
    accepted = []
    for path, entry in _integrate_records(eval_dir):
        overlay = str(entry.get("accepted_overlay") or "")
        if entry.get("gate") == "accepted" and entry.get("ab_complete") and _overlay_dir(overlay):
            accepted.append({**entry, "integrate_result": str(path)})
    return accepted


def _director_speedup(validation: dict[str, Any]) -> float | None:
    """The weighted speedup GEAK's director reports for a correct rewrite, if it is a gain.

    GEAK's e2e kernel layer writes no timing receipt, so unlike kernel mode the figure is
    taken as reported; retention still decides on Quant-Perf's own measurements.
    """
    verdict = parse_director_validation(validation)
    speedup = validation.get("director_verified_speedup_weighted")
    if (
        verdict["round_evaluation"]["correctness"]["success"] is not True
        or verdict["director_status"] not in {"accepted", "flagged"}
        or not isinstance(speedup, int | float)
        or isinstance(speedup, bool)
        or not math.isfinite(speedup)
        or speedup <= 1.0
    ):
        return None
    return float(speedup)


def _repo_relpath(path: str, repo: str) -> str:
    """``path`` relative to ``repo``, also when GEAK recorded it in another checkout of it
    or relative to the session it ran in."""
    source = PurePosixPath(path)
    if source.is_absolute():
        try:
            relpath = Path(os.path.realpath(path)).relative_to(os.path.realpath(repo)).as_posix()
        except ValueError:
            relpath = ""
        if relpath and (Path(repo) / relpath).is_file():
            return relpath
    parts = source.parts[1:] if source.is_absolute() else source.parts
    for start in range(len(parts)):
        candidate = PurePosixPath(*parts[start:])
        if (Path(repo) / candidate).is_file():
            return str(candidate)
    return ""


def _task_dir(eval_dir: Path, team_dir: Path) -> Path:
    """The task a kernel-layer team optimized: GEAK's extracted kernel task, or the
    baseline a surgeon team carries with it."""
    task_dir = eval_dir / "kernels" / team_dir.name
    if not (task_dir / "meta.json").is_file() and (team_dir / "baseline" / "meta.json").is_file():
        return team_dir / "baseline"
    return task_dir


def _validated_changes(task_dir: Path, patch: Path) -> dict[str, tuple[bytes | None, bytes]] | None:
    """What GEAK's final patch changes in the kernel sources it extracted, as
    ``{path in kernel_src: (extracted, validated)}``; ``None`` if it does not apply."""
    extracted = task_dir / "kernel_src"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "kernel_src"
        if extracted.is_dir():
            shutil.copytree(extracted, root)
        subprocess.run(["git", "init", "-q"], cwd=tmp, check=True, capture_output=True)
        applied = subprocess.run(["git", "apply", "--recount", "-p1", str(patch)], cwd=tmp, capture_output=True)
        if applied.returncode != 0 or not root.is_dir():
            return None
        changes = {}
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            name = path.relative_to(root).as_posix()
            before = (extracted / name).read_bytes() if (extracted / name).is_file() else None
            after = path.read_bytes()
            if after != before:
                changes[name] = (before, after)
        return changes


def _kernel_src_root(relpath: str, names: set[str]) -> PurePosixPath:
    """The repository directory ``kernel_src`` stands for: GEAK extracts a kernel's files
    either flat or under their package path."""
    matches = [name for name in names if relpath == name or relpath.endswith(f"/{name}")]
    if not matches:
        return PurePosixPath(relpath).parent
    return PurePosixPath(relpath[: len(relpath) - len(max(matches, key=len))] or ".")


def _file_patch(name: str, before: str, after: str) -> str:
    """A ``git apply`` section that turns ``before`` into ``after`` in ``name``."""
    lines = [f"diff --git a/{name} b/{name}\n"]
    for line in difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{name}", f"b/{name}"
    ):
        lines.append(line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n")
    return "".join(lines)


def _validated_patch(
    name: str,
    team_dir: Path,
    task_dir: Path,
    validation: dict[str, Any],
    spec: Spec,
    out_dir: Path,
) -> dict[str, Any]:
    """A validated rewrite as a source patch on the managed worktree that holds the kernel."""
    patch = Path(str(validation.get("final_patch") or "final_patch.diff"))
    patch = patch if patch.is_absolute() else team_dir / patch
    if not patch.is_file() or not patch.stat().st_size:
        return {"reason": "GEAK left no final patch"}
    changes = _validated_changes(task_dir, patch)
    if changes is None:
        return {"reason": f"{patch} does not apply to the sources GEAK extracted"}
    source = str((_read_result(task_dir / "meta.json") or {}).get("source_path_in_sglang") or "")
    repo = relpath = ""
    for worktree in (spec.framework_worktree, spec.kernel_worktree):
        relpath = _repo_relpath(source, worktree) if worktree and source else ""
        if relpath:
            repo = worktree
            break
    else:
        return {"reason": f"{source or name} is not in a managed worktree"}
    extracted = task_dir / "kernel_src"
    names = set(changes)
    if extracted.is_dir():
        names.update(path.relative_to(extracted).as_posix() for path in extracted.rglob("*") if path.is_file())
    root = _kernel_src_root(relpath, names)
    sections, allowed = [], []
    for file_name, (original, after) in sorted(changes.items()):
        repo_path = str(root / file_name)
        target = Path(repo) / repo_path
        if not target.is_file():
            return {"reason": f"{file_name} has no counterpart at {repo_path}"}
        before = target.read_bytes()
        if original is not None and original != before:
            return {"reason": f"{target} changed since GEAK extracted it"}
        if after != before:
            sections.append(_file_patch(repo_path, before.decode("utf-8"), after.decode("utf-8")))
            allowed.append(repo_path)
    if not sections:
        return {"reason": "the final patch changes no source"}
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_path = out_dir / f"{name}.diff"
    patch_path.write_text("".join(sections), encoding="utf-8")
    kernel_src = str(Path(repo) / relpath)
    prepared = prepare_kernel_patch(
        str(patch_path), kernel_src, repo, explicitly_allowed_files=tuple(allowed), workspace_dir=repo
    )
    if not prepared.accepted:
        return {"reason": prepared.reason}
    return {
        "best_patch": prepared.path,
        "kernel_src": kernel_src,
        "kernel_repo": repo,
        "kernel_relpath": relpath,
        "patch_changed_files": list(prepared.changed_files),
        "patch_requires_rebuild": prepared.requires_rebuild,
    }


def validated_kernel_patches(result: dict[str, Any], spec: Spec, out_dir: str | Path) -> list[dict[str, Any]]:
    """Kernel rewrites GEAK's director validated but its integrate gate never judged.

    A run that stops at its budget can leave a validated rewrite that never reached the
    serving A/B. The best rewrite of each such kernel becomes a source patch on the
    managed worktree that holds it, for Quant-Perf's accuracy gate and throughput
    retention to judge on top of the accepted overlay. Entries that could not become a
    patch carry a ``reason`` instead.
    """
    eval_dir = Path(str(result.get("eval_dir") or ""))
    if not result.get("eval_dir") or not eval_dir.is_dir():
        return []
    judged = {
        _kernel_name(str(entry.get("short_name") or ""))
        for _, entry in _integrate_records(eval_dir)
        if entry.get("ab_complete")
    }
    judged.update(
        _kernel_name(name)
        for name in _entry_names(result.get("accepted_kernels")) + _entry_names(result.get("accepted_heads"))
    )
    best: dict[str, tuple[float, Path, Path, dict[str, Any]]] = {}
    for record in sorted(eval_dir.glob("kernels/_exp/team_*/*/director_validation.json")):
        validation = _read_result(record) or {}
        speedup = _director_speedup(validation)
        team_dir = record.parent
        task_dir = _task_dir(eval_dir, team_dir)
        name = str(
            (_read_result(task_dir / "meta.json") or {}).get("short_name") or team_dir.name.removesuffix("_task")
        )
        if speedup is None or name in judged or (name in best and speedup <= best[name][0]):
            continue
        best[name] = (speedup, team_dir, task_dir, validation)
    patches = []
    for name, (speedup, team_dir, task_dir, validation) in sorted(best.items()):
        entry: dict[str, Any] = {"kernel_name": name, "verified_speedup": speedup, "artifacts_dir": str(team_dir)}
        try:
            entry.update(_validated_patch(name, team_dir, task_dir, validation, spec, Path(out_dir)))
        except (OSError, UnicodeDecodeError, subprocess.CalledProcessError) as exc:
            entry["reason"] = f"could not rebuild the validated sources: {exc}"
        patches.append(entry)
    return patches


def _kernel_name(name: str) -> str:
    """A GEAK kernel name without the regime a head was integrated for, as in ``attn[decode]``."""
    return name.split("[", 1)[0]


def _entry_names(entries: Any) -> list[str]:
    names = []
    for entry in entries or []:
        if isinstance(entry, dict):
            entry = entry.get("short_name") or entry.get("name") or entry.get("kernel") or ""
        if entry:
            names.append(str(entry))
    return names


def summarize(result: dict[str, Any], handoff: dict[str, Any]) -> dict[str, Any]:
    """The part of a GEAK e2e result the session state and reports keep."""
    keys = (
        "status",
        "error_class",
        "error",
        "eval_dir",
        "baseline_throughput_tok_s",
        "final_throughput_tok_s",
        "throughput_speedup",
        "output_parity",
        "final_overlay",
        "final_patch",
        "final_launch_script",
        "report_path",
        "kernel_journey_path",
        "recovered_from_disk",
    )
    summary = {key: result[key] for key in keys if result.get(key) is not None}
    summary["accepted_kernels"] = _entry_names(result.get("accepted_kernels"))
    summary["accepted_heads"] = _entry_names(result.get("accepted_heads"))
    summary["accepted_integrations"] = [
        {key: entry.get(key) for key in ("short_name", "e2e_delta_pct", "output_parity", "accepted_overlay")}
        for entry in accepted_integrations(str(result.get("eval_dir") or ""))
    ]
    accepted_flags = str((result.get("accepted_config") or {}).get("flags") or "")
    if accepted_flags and accepted_flags.split() != str(handoff.get("accepted_flags") or "").split():
        # Runtime candidates carry environment only; Quant-Perf validates the
        # overlay under its own engine flags.
        summary["unapplied_flags"] = accepted_flags
    return summary


def runtime_candidate(result: dict[str, Any], handoff: dict[str, Any]) -> dict[str, Any] | None:
    """GEAK's validated deliverable as a Quant-Perf runtime candidate, if it has one.

    Without a final overlay (for example when the run hit its budget before Finalize and
    run_e2e.py recovered a no-gain result), the last overlay the integrate gate accepted
    is offered instead.
    """
    # run_e2e.py fills these with default paths even when Finalize never wrote them.
    artifacts = {
        f"geak_e2e_{key}": str(result[key])
        for key in ("final_patch", "final_launch_script", "report_path", "eval_dir")
        if result.get(key) and Path(str(result[key])).exists()
    }
    overlay = _overlay_dir(str(result.get("final_overlay") or "")) if result.get("status") == "ok" else ""
    speedup = result.get("throughput_speedup")
    added: dict[str, str] = {}
    if overlay:
        seeded = _parse_env_assignments(str(handoff.get("accepted_env") or ""))
        accepted_env = _parse_env_assignments(str((result.get("accepted_config") or {}).get("env") or ""))
        added = {
            key: value for key, value in accepted_env.items() if key not in _GEAK_OWNED_ENV and seeded.get(key) != value
        }
    else:
        integrations = accepted_integrations(str(result.get("eval_dir") or ""))
        if not integrations:
            return None
        last = integrations[-1]
        overlay = _overlay_dir(str(last["accepted_overlay"]))
        speedup = 1.0 + float(last.get("e2e_delta_pct") or 0.0) / 100.0
        artifacts["geak_e2e_integrate_result"] = last["integrate_result"]
    return {
        "name": "geak_e2e_overlay",
        "phase": PHASE,
        "runtime_env": {OVERLAY_PYTHONPATH_ENV: overlay, **added},
        "artifacts": artifacts,
        "micro_speedup": speedup,
    }
