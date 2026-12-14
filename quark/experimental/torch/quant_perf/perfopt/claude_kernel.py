#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Kernel optimization by Claude Code directly, the alternative to GEAK's kernel_workflow.

Each ranked kernel's candidate worktree goes to one Claude Code session, which edits the kernel in
place and writes a correctness and timing harness that loads the baseline and the edited code side
by side through ``kernel_views``, the baseline from a pristine copy of every file it may edit.
Quant-Perf keeps only the edits a kernel patch may contain and re-runs the harness on exactly those.
The run must cover the traced workload cases one to one and import every edited module from both
sides, and the harness must report parity once the edits are reverted. The report has the shape
GEAK returns, so patch preparation, the accuracy gate and throughput retention decide the same way
for both.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.evaluation.execution import (
    aiter_cache_lease,
    run_isolated_subprocess,
    subprocess_text,
)
from quark.experimental.torch.quant_perf.llm.audit import append_llm_call
from quark.experimental.torch.quant_perf.llm.usage import Invocation
from quark.experimental.torch.quant_perf.llm.usage_adapters import CLAUDE_ADAPTER, run_claude
from quark.experimental.torch.quant_perf.perfopt import kernel_views
from quark.experimental.torch.quant_perf.perfopt.geak import prepare_kernel_task
from quark.experimental.torch.quant_perf.perfopt.guardrails import geak_execution_skip_reason
from quark.experimental.torch.quant_perf.perfopt.kernel_workflow import (
    EDITABLE_SOURCE_SUFFIXES,
    kernel_build_env,
    kernel_patch_path_violation,
    kernel_patch_target_violation,
)
from quark.experimental.torch.quant_perf.perfopt.workload_contract import ServingWorkload, WorkloadContract
from quark.experimental.torch.quant_perf.repair.agent_loop import agent_text, parse_summary
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility

logger = logging.getLogger(__name__)

MICRO_SPEEDUP_SOURCE = "claude_harness_recheck"
# A harness run compiles both kernel versions for every case before timing them.
_HARNESS_TIMEOUT_S = 1800.0
# Asked of the session so its last harness run fits inside the hard timeout.
_WRAP_UP_S = 600.0
# With its edits reverted, the harness compares the kernel with itself.
_PARITY_TOLERANCE = 0.1
# Inherited by everything the session starts, so leftovers can be found once it ends.
_SESSION_ENV = "QUARK_QUANT_PERF_KERNEL_SESSION"
_BASELINE_DIR = "baseline"


@dataclass
class _Measurement:
    correctness: bool | None = None
    speedup: float | None = None
    cases: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    error: str = ""
    returncode: int | None = None
    seconds: float = 0.0


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "--literal-pathspecs", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout


def _paths(output: str) -> list[str]:
    return [path for path in output.split("\0") if path]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _positive(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _call_count(value: Any) -> int | None:
    return int(value) if _positive(value) and float(value).is_integer() else None


def _case_problem(case: Any) -> str:
    """Why one case of a harness result is not complete evidence, or "" when it is."""
    if not isinstance(case, dict):
        return "is not an object"
    if not isinstance(case.get("dims"), list) or not isinstance(case.get("dtypes"), list):
        return "reports no dims and dtypes lists"
    if _call_count(case.get("count")) is None:
        return "reports no positive integer count"
    if not (_positive(case.get("baseline_ms")) and _positive(case.get("optimized_ms"))):
        return "reports no positive baseline_ms and optimized_ms"
    if not isinstance(case.get("passed"), bool):
        return "reports no boolean passed verdict"
    return ""


def _harness_cases(raw_cases: Any) -> tuple[list[dict[str, Any]], str]:
    """The per-case results of a harness with integer counts, or why they are not complete evidence."""
    if not isinstance(raw_cases, list) or not raw_cases:
        return [], "the harness reported no per-case results"
    for index, case in enumerate(raw_cases):
        reason = _case_problem(case)
        if reason:
            return [], f"harness case {index} {reason}"
    return [{**case, "count": _call_count(case["count"])} for case in raw_cases], ""


def _measure(harness: Path, scratch: Path, env: dict[str, str], label: str) -> _Measurement:
    """Run the session's harness in its own process group and read its JSON contract."""
    if not harness.is_file():
        return _Measurement(error="the session left no harness")
    output = scratch / f"{label}.json"
    receipt = scratch / f"{label}.views.json"
    output.unlink(missing_ok=True)
    receipt.unlink(missing_ok=True)
    started = time.monotonic()
    try:
        proc = run_isolated_subprocess(
            [sys.executable, str(harness), "--output", str(output)],
            timeout=_HARNESS_TIMEOUT_S,
            env={**env, kernel_views.RECEIPT_ENV: str(receipt)},
            cwd=scratch,
            output_path=scratch / f"{label}.log",
        )
    except subprocess.TimeoutExpired:
        return _Measurement(error=f"the harness ran past {_HARNESS_TIMEOUT_S:.0f}s; see {label}.log")
    finally:
        _stop_session_processes(env.get(_SESSION_ENV, ""))
    seconds = round(time.monotonic() - started, 1)
    if proc.returncode != 0:
        return _Measurement(
            error=f"the harness exited {proc.returncode}; see {label}.log", returncode=proc.returncode, seconds=seconds
        )
    try:
        result = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
    if not isinstance(result, dict):
        return _Measurement(
            error=f"the harness wrote no JSON result; see {label}.log", returncode=proc.returncode, seconds=seconds
        )
    notes = str(result.get("notes") or "")[:2000]
    cases, problem = _harness_cases(result.get("per_case"))
    if problem:
        return _Measurement(error=problem, notes=notes, returncode=proc.returncode, seconds=seconds)
    correctness = {"pass": True, "fail": False}.get(str(result.get("correctness")).strip().lower())
    if correctness is None:
        return _Measurement(
            cases=cases,
            notes=notes,
            error="the harness reported no pass/fail verdict",
            returncode=proc.returncode,
            seconds=seconds,
        )
    if not all(case["passed"] for case in cases):
        correctness = False
    # Weighted by each case's serving calls: the total-time speedup over the workload.
    speedup = sum(case["count"] * case["baseline_ms"] for case in cases) / sum(
        case["count"] * case["optimized_ms"] for case in cases
    )
    return _Measurement(
        correctness=correctness,
        speedup=speedup,
        cases=cases,
        notes=notes,
        returncode=proc.returncode,
        seconds=seconds,
    )


def _workload_violation(contract: WorkloadContract | None, cases: list[dict[str, Any]]) -> str:
    """Why the rechecked cases do not reproduce the traced workload one to one, or "" when they do."""
    if contract is None:
        return ""
    measured = [
        {"dims": case["dims"], "dtypes": case["dtypes"], "count": case["count"], "latency_ms": case["baseline_ms"]}
        for case in cases
    ]
    return contract.case_mismatch(measured, subject="Claude Code harness")


def _view_receipt(receipt: Path) -> dict[str, dict[str, str]]:
    """The editable files each side of kernel_views loaded, with the SHA-256 of what it ran."""
    try:
        loaded = json.loads(receipt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        loaded = {}
    sides = loaded if isinstance(loaded, dict) else {}
    receipts: dict[str, dict[str, str]] = {}
    for side in kernel_views.SIDES:
        entries = sides.get(side)
        if not isinstance(entries, dict):
            entries = {}
        receipts[side] = {str(path): str(digest) for path, digest in entries.items()}
    return receipts


def _unviewed_edits(kept: list[str], loaded: dict[str, dict[str, str]]) -> list[str]:
    """Edited Python modules the harness did not import through both sides of kernel_views."""
    return [
        path
        for path in kept
        if kernel_views.module_name(path) and not all(path in loaded[side] for side in kernel_views.SIDES)
    ]


def _source_changes(repo: Path, base: str, patched: dict[str, str], untracked_before: set[str]) -> list[str]:
    """Repository files that are not ``base`` with exactly the ``patched`` contents, bytecode caches aside."""
    differing = set(_paths(_git(repo, "diff", "--no-renames", "--name-only", "-z", base)))
    changed = {path for path in differing if path not in patched}
    changed.update(
        path for path, digest in patched.items() if not (repo / path).is_file() or _sha256(repo / path) != digest
    )
    created = set(_paths(_git(repo, "ls-files", "--others", "--exclude-standard", "-z"))) - untracked_before
    changed.update(path for path in created if "__pycache__" not in PurePosixPath(path).parts)
    return sorted(changed)


def _tampering(
    repo: Path,
    base: str,
    patched: dict[str, str],
    untracked_before: set[str],
    loaded: dict[str, dict[str, str]],
    expected: dict[str, dict[str, str]],
) -> str:
    """Why a harness run did not verify ``patched`` against the baseline, or "" when it did."""
    changed = _source_changes(repo, base, patched, untracked_before)
    if changed:
        return f"the harness changed {', '.join(changed)} in the repository during verification"
    mismatched = [
        f"{side} {path}"
        for side in kernel_views.SIDES
        for path, digest in sorted(loaded[side].items())
        if expected[side].get(path) != digest
    ]
    if mismatched:
        return f"kernel_views loaded {', '.join(mismatched)} with content other than the baseline and the saved patch"
    return ""


def _scope(kernel_rel: str, explicitly_allowed_files: tuple[str, ...]) -> tuple[str, ...]:
    return (PurePosixPath(kernel_rel).parent.as_posix(), *explicitly_allowed_files)


def _write_views(repo: Path, base: str, scope: tuple[str, ...], scratch: Path) -> list[str]:
    """Copy every tracked file in ``scope`` as of ``base`` into the scratch baseline and install kernel_views."""
    files = [
        entry.split("\t", 1)[1]
        for entry in _paths(_git(repo, "ls-tree", "-r", "-z", base, "--", *scope))
        if entry.split(" ", 1)[0] in {"100644", "100755"}
    ]
    # git archive fails on a path that matches nothing, such as a launcher missing at the baseline.
    matched = [
        entry for entry in scope if entry == "." or any(path == entry or path.startswith(f"{entry}/") for path in files)
    ]
    root = scratch / _BASELINE_DIR
    root.mkdir(parents=True, exist_ok=True)
    if matched:
        archive = subprocess.run(
            ["git", "--literal-pathspecs", "archive", "--format=tar", base, "--", *matched],
            cwd=repo,
            capture_output=True,
            check=True,
        ).stdout
        wanted = set(files)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            for member in tar:
                content = tar.extractfile(member) if member.isfile() and member.name in wanted else None
                if content is not None:
                    target = root / member.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content.read())
    shutil.copy2(kernel_views.__file__, scratch / "kernel_views.py")
    manifest = {"roots": {"baseline": str(root), "candidate": str(repo)}, "files": files}
    (scratch / kernel_views.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return files


def _views_digest(scratch: Path) -> str:
    """Fingerprint of the pristine baseline files, kernel_views and its manifest, ignoring bytecode caches."""
    root = scratch / _BASELINE_DIR
    baseline = sorted(
        path for path in root.rglob("*") if not path.is_dir() and "__pycache__" not in path.relative_to(root).parts
    )
    digest = hashlib.sha256()
    for path in [*baseline, scratch / "kernel_views.py", scratch / kernel_views.MANIFEST]:
        digest.update(path.relative_to(scratch).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest() if path.is_file() else b"missing")
    return digest.hexdigest()


def _scoped_diff(
    repo: Path, base: str, kernel_rel: str, explicitly_allowed_files: tuple[str, ...]
) -> tuple[list[str], str]:
    """Tracked files modified since ``base`` that a kernel patch may contain, and their diff."""
    scope = _scope(kernel_rel, explicitly_allowed_files)
    modified = _paths(_git(repo, "diff", "--no-renames", "--diff-filter=M", "--name-only", "-z", base, "--", *scope))
    if not modified:
        return [], ""
    binary = {
        entry.split("\t", 2)[2]
        for entry in _paths(_git(repo, "diff", "--no-renames", "--numstat", "-z", base, "--", *modified))
        if entry.startswith("-\t-\t")
    }
    kept = [
        path
        for path in modified
        if path not in binary
        and not kernel_patch_path_violation(path, kernel_rel, explicitly_allowed_files, tracked=True)
    ]
    if not kept:
        return [], ""
    return kept, _git(repo, "diff", "--no-renames", "--binary", base, "--", *kept)


def _keep_scoped_edits(
    repo: Path, base: str, kernel_rel: str, explicitly_allowed_files: tuple[str, ...], untracked_before: set[str]
) -> tuple[list[str], str, list[str]]:
    """Reduce the worktree to the modifications a kernel patch may contain.

    Returns the kept files, their diff with paths relative to the repository, and the other
    changes the session made, which are discarded.
    """
    kept, patch = _scoped_diff(repo, base, kernel_rel, explicitly_allowed_files)
    changed = set(_paths(_git(repo, "diff", "--no-renames", "--name-only", "-z", base)))
    created = set(_paths(_git(repo, "ls-files", "--others", "--exclude-standard", "-z"))) - untracked_before
    discarded = sorted((changed | created) - set(kept))
    _restore(repo, base, patch, untracked_before)
    return kept, patch, discarded


def _restore(repo: Path, base: str, patch: str, untracked_before: set[str]) -> None:
    """Reset the worktree to ``base`` with only ``patch`` applied, removing files created since ``untracked_before``."""
    created = set(_paths(_git(repo, "ls-files", "--others", "--exclude-standard", "-z"))) - untracked_before
    _git(repo, "reset", "-q", "--hard", base)
    for path in created:
        target = repo / path
        if target.is_file() or target.is_symlink():
            target.unlink()
    if patch:
        subprocess.run(["git", "apply", "--binary", "-"], input=patch, cwd=repo, text=True, check=True)


def _agent_env(
    runtime_env: dict[str, str], gpu_id: int, repo: Path, run_dir: str, scratch: Path, session_id: str
) -> dict[str, str]:
    env = config.build_subprocess_env({**os.environ, **runtime_env})
    env["IS_SANDBOX"] = "1"
    configure_gpu_visibility(env, gpu_id, 1)
    env.update(kernel_build_env(str(repo), run_dir))
    env["TRITON_CACHE_DIR"] = str(scratch / "triton_cache")
    env[_SESSION_ENV] = session_id
    return env


def _stop_session_processes(session_id: str) -> int:
    """Kill processes the session left running, such as a harness still holding the GPU."""
    if not session_id:
        return 0
    marker = f"{_SESSION_ENV}={session_id}".encode()
    stopped = 0
    proc = Path("/proc")
    for entry in proc.iterdir() if proc.is_dir() else ():
        if not entry.name.isdecimal():
            continue
        try:
            if marker in (entry / "environ").read_bytes().split(b"\0"):
                os.kill(int(entry.name), signal.SIGKILL)
                stopped += 1
        except OSError:
            continue
    return stopped


def _prompt(
    *,
    task: str,
    repo: Path,
    kernel_rel: str,
    kernel_dir: str,
    explicitly_allowed_files: tuple[str, ...],
    scratch: Path,
    workload: Path | None,
    gpu_id: int,
    deadline: datetime,
    wrap_up: datetime,
) -> str:
    sources = f"tracked source files ({', '.join(sorted(EDITABLE_SOURCE_SUFFIXES))})"
    scope = f"{sources} under {kernel_dir}/" if kernel_dir else f"{sources} in the repository"
    extra = (
        "\nYou may also edit these tracked files, the kernel's launcher, config or companion sources: "
        + ", ".join(explicitly_allowed_files)
        if explicitly_allowed_files
        else ""
    )
    workload_line = (
        f"- Workload cases traced from the serving run: {workload} (authoritative shapes, dtypes and call counts).\n"
        if workload is not None
        else ""
    )
    kernel_module = kernel_views.module_name(kernel_rel)
    kernel_entry = (
        f"load the kernel with `kernel_views.baseline({kernel_module!r})` and `kernel_views.candidate({kernel_module!r})`"
        if kernel_module
        else f"build the kernel from `kernel_views.baseline_path({kernel_rel!r})` and "
        f"`kernel_views.candidate_path({kernel_rel!r})`"
    )
    return f"""You are optimizing one GPU kernel that an LLM serving engine runs on AMD Instinct GPUs (ROCm).
Make the kernel faster for the serving workload below without changing its results.

Repository: {repo} (the current directory, a git worktree at the serving baseline).
Kernel file: {kernel_rel}
You may edit only {scope}{extra}
Edits to any other file are discarded. Do not create, delete or rename files in the repository, do not change other
directories, and keep the kernel's call signature and the behaviour its callers rely on. Changes must stay correct for
every input the serving engine can pass, not only for the benchmark shapes, and must not break CUDA/HIP graph capture.
Make the GPU work faster: the engine replays decode from CUDA/HIP graphs, so host-side launch overhead is not
what serving pays. Do not bypass or reimplement the launch machinery of Triton or the framework, for example
by calling compiled kernels directly.

Scratch directory, outside the repository and yours to use: {scratch}
- {scratch / _BASELINE_DIR}: a pristine copy of every file you may edit, at its repository path. Never modify it,
  kernel_views.py or kernel_views.json.
- {scratch}/kernel_views.py loads the baseline and your version side by side. After `import kernel_views` (a script's own
  directory is on sys.path), `kernel_views.baseline(name)` imports an editable module from the pristine copy and
  `kernel_views.candidate(name)` from the repository. While a side loads, every editable module the code imports comes
  from that side. Modules you may not edit and packages are shared, so leave __init__.py files unchanged: an edit to
  one cannot be compared and voids the run. Module names are dotted repository paths: {kernel_entry}.
  `kernel_views.baseline_path(path)` and `kernel_views.candidate_path(path)` locate both versions of other editable
  files, such as C++/HIP sources.
{workload_line}- GPU: the process sees one GPU (physical id {gpu_id}); use device 0.

Deliverables
1. {scratch}/harness.py, runnable as `python {scratch}/harness.py --output <file.json>` from any directory:
   - load the baseline and the optimized code through kernel_views on every run, and import every module you edit
     through both sides: Quant-Perf rejects a run in which an edited module was not. Import the framework modules the
     kernel needs before loading the two sides, and when a module registers custom operators at import time, skip
     that registration while its copies load. Compile C++/HIP sources from both locations into separately named
     extensions;
   - build inputs for every workload case with the exact shapes, dtypes, strides and value ranges the serving
     engine uses, including quantization scales, with fixed seeds;
   - check the optimized outputs against the baseline outputs with tolerances suited to the dtypes;
   - time the GPU work of baseline and optimized under the same conditions: capture each call in a CUDA/HIP
     graph (torch.cuda.CUDAGraph) and time its replays with warm-up and repetitions, or, only when capture is
     impossible, many back-to-back launches between two events; report the median milliseconds per call;
   - write JSON {{"correctness": "pass" or "fail", "per_case": [{{"case": str, "dims": [[int]], "dtypes": [str],
     "count": int, "baseline_ms": float, "optimized_ms": float, "max_abs_err": float, "passed": bool}}], "notes": str}}
     with one entry per workload case. dims and dtypes describe the case's tensor arguments that the workload case
     lists, in its order, read from the tensors you pass (leave out the ones the kernel does not take); count is the
     case's call count in the workload, 1 without a workload file. Quant-Perf matches the entries to the workload
     cases one to one;
   - exit 0 whenever it ran, even when correctness fails; any other exit status voids the run;
   - never write to the repository: Quant-Perf rejects a run that changes it, or whose kernel_views loads differ
     from your saved edits and the pristine copy.
2. Your best correct version of the kernel, in place in the repository.

Process
- Build the harness first, and run it while the kernel is still unchanged: it must report parity.
- Then optimize, re-running the harness after every change, and keep the best correct version. Favour the
  cases with the largest count. If nothing beats the baseline, restore the file with `git checkout -- {kernel_rel}`.
- Quant-Perf re-runs your harness afterwards, also once with your edits reverted, and keeps only edits to the
  files you may edit; it then checks accuracy and end-to-end throughput itself.

Time
- Now: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. The session is stopped at {deadline:%H:%M} UTC.
- Stop exploring at {wrap_up:%H:%M} UTC: leave your best correct version in place, make sure the harness passes, and finish.

Finish with one line of JSON: {{"success": bool, "speedup_weighted": float, "changed_files": [str], "summary": str}}

Task details from the profiler:
{task}
"""


def run_claude_kernel(
    kernel_file: str,
    task: str,
    model: str,
    gpu_id: int,
    run_dir: str,
    *,
    session_dir: str = "",
    kernel_name: str = "",
    source_binding: dict[str, Any] | None = None,
    knowledge_ids: list[str] | None = None,
    timeout_s: float = 5400.0,
    runtime_env: dict[str, str] | None = None,
    explicitly_allowed_files: tuple[str, ...] = (),
    serving: ServingWorkload | None = None,
) -> dict[str, Any]:
    """Optimize ONE kernel with a Claude Code session; return a GEAK-shaped report."""
    skip_reason = geak_execution_skip_reason(kernel_name, str((source_binding or {}).get("source_symbol") or ""))
    if skip_reason:
        return {
            "execution_status": "skipped",
            "watchdog_status": "unsupported_execution",
            "verified_speedup": None,
            "error": skip_reason,
        }

    repo = Path(str((source_binding or {}).get("source_repo") or Path(kernel_file).parent)).resolve()
    kernel_path = Path(kernel_file).resolve()
    kernel_rel = kernel_path.relative_to(repo).as_posix()
    kernel_dir = "" if Path(kernel_rel).parent == Path(".") else Path(kernel_rel).parent.as_posix()
    scratch = Path(run_dir).resolve() / "claude"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    base = _git(repo, "rev-parse", "HEAD").strip()
    view_files = _write_views(repo, base, _scope(kernel_rel, explicitly_allowed_files), scratch)
    views_digest = _views_digest(scratch)
    baseline_files = {path: _sha256(scratch / _BASELINE_DIR / path) for path in view_files}

    workload_contract = prepare_kernel_task(run_dir, session_dir, kernel_name, source_binding, serving=serving)
    workload: Path | None = None
    if workload_contract is not None:
        workload = scratch / "workload.json"
        shutil.copy2(workload_contract.spec_path, workload)
    effective_task = task + (workload_contract.prompt_suffix() if workload_contract is not None else "")

    effort = config.codegen_effort()
    started = datetime.now(UTC)
    deadline = started + timedelta(seconds=timeout_s)
    wrap_up = deadline - timedelta(seconds=min(_WRAP_UP_S, timeout_s / 4))
    prompt = _prompt(
        task=effective_task,
        repo=repo,
        kernel_rel=kernel_rel,
        kernel_dir=kernel_dir,
        explicitly_allowed_files=explicitly_allowed_files,
        scratch=scratch,
        workload=workload,
        gpu_id=gpu_id,
        deadline=deadline,
        wrap_up=wrap_up,
    )
    (scratch / "prompt.txt").write_text(prompt, encoding="utf-8")
    session_id = str(uuid.uuid4())
    env = _agent_env(dict(runtime_env or {}), gpu_id, repo, run_dir, scratch, session_id)
    untracked_before = set(_paths(_git(repo, "ls-files", "--others", "--exclude-standard", "-z")))

    usage = Invocation(
        session_dir or None,
        stage="perfopt",
        call_type="kernel_optimization",
        source="cli",
        model=model,
        adapter=CLAUDE_ADAPTER,
    )
    usage.bind_source(session_id=session_id)
    command = [
        config.claude_bin() or "claude",
        "-p",
        "--model",
        model,
        "--effort",
        effort,
        "--dangerously-skip-permissions",
        "--add-dir",
        str(scratch),
        "--output-format",
        "stream-json",
        "--verbose",
        "--session-id",
        session_id,
        prompt,
    ]
    t0 = time.monotonic()
    try:
        # Holding the lease marks the AITER cache as managed, which lets the recheck clear the
        # build locks of session processes that are killed below.
        with aiter_cache_lease(env):
            result = run_claude(command, observe=usage.observe_message, timeout=timeout_s, env=env, cwd=str(repo))
        stdout, stderr = result.stdout, result.stderr
        execution_status = "completed" if result.returncode == 0 else "error"
        error = "" if result.returncode == 0 else f"claude exited {result.returncode}: {stderr[-500:]}"
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = subprocess_text(exc.stdout), subprocess_text(exc.stderr)
        execution_status, error = "timed_out", ""
    except BaseException:
        usage.finish_native("failed")
        raise
    finally:
        stray = _stop_session_processes(session_id)
        if stray:
            logger.warning("Stopped %d processes the Claude Code session on %s left running", stray, kernel_rel)
    usage.finish_native({"completed": "returned", "timed_out": "timed_out"}.get(execution_status, "failed"))
    elapsed = time.monotonic() - t0
    (scratch / "agent.stream.jsonl").write_text(stdout, encoding="utf-8")
    (scratch / "agent.stderr.txt").write_text(stderr, encoding="utf-8")
    text = agent_text(stdout)
    final_event = parse_summary(stdout)
    summary = parse_summary(text)

    kept, patch_text, discarded = _keep_scoped_edits(repo, base, kernel_rel, explicitly_allowed_files, untracked_before)
    baseline_intact = _views_digest(scratch) == views_digest
    patch = ""
    measured = _Measurement()
    parity = _Measurement()
    workload_violation = ""
    harness = scratch / "harness.py"
    if patch_text:
        patch_path = Path(run_dir) / "claude_patch.diff"
        patch_path.write_text(patch_text, encoding="utf-8")
        patch = str(patch_path)
        target_violation = kernel_patch_target_violation(kept, kernel_rel, explicitly_allowed_files)
        if target_violation:
            measured = _Measurement(error=target_violation)
        elif not baseline_intact:
            measured = _Measurement(correctness=False, error="the pristine baseline copy was modified")
        else:
            # The saved patch is what gets delivered, so each run must verify exactly it: the
            # repository may not change, and kernel_views must have run the expected bytes.
            patched = {path: _sha256(repo / path) for path in kept}
            expected = {"baseline": baseline_files, "candidate": {**baseline_files, **patched}}
            measured = _measure(harness, scratch, env, "recheck")
            loaded = _view_receipt(scratch / "recheck.views.json")
            tampering = _tampering(repo, base, patched, untracked_before, loaded, expected)
            if not tampering and measured.cases:
                workload_violation = _workload_violation(workload_contract, measured.cases)
            unviewed = _unviewed_edits(kept, loaded) if measured.cases else []
            if tampering:
                _restore(repo, base, patch_text, untracked_before)
                measured = _Measurement(
                    correctness=False,
                    cases=measured.cases,
                    notes=measured.notes,
                    error=tampering,
                    returncode=measured.returncode,
                    seconds=measured.seconds,
                )
            elif workload_violation or unviewed:
                measured = _Measurement(
                    cases=measured.cases,
                    notes=measured.notes,
                    error=workload_violation
                    or f"the harness did not import the edited {', '.join(unviewed)} through both kernel_views sides",
                    returncode=measured.returncode,
                    seconds=measured.seconds,
                )
            elif measured.correctness is True and measured.speedup is not None and measured.speedup > 1.0:
                _git(repo, "checkout", base, "--", *kept)
                try:
                    parity = _measure(harness, scratch, env, "parity")
                    tampering = _tampering(
                        repo,
                        base,
                        {},
                        untracked_before,
                        _view_receipt(scratch / "parity.views.json"),
                        {"baseline": baseline_files, "candidate": baseline_files},
                    )
                finally:
                    _restore(repo, base, patch_text, untracked_before)
                if tampering:
                    measured = _Measurement(
                        correctness=False,
                        cases=measured.cases,
                        notes=measured.notes,
                        error=tampering,
                        returncode=measured.returncode,
                        seconds=measured.seconds,
                    )
                elif (
                    parity.correctness is not True
                    or parity.speedup is None
                    or abs(parity.speedup - 1.0) > _PARITY_TOLERANCE
                ):
                    reported = f"{parity.speedup:.3f}x" if parity.speedup is not None else parity.error
                    measured = _Measurement(
                        cases=measured.cases,
                        notes=measured.notes,
                        error=f"with the edits reverted the harness reported {reported}, not parity",
                        returncode=measured.returncode,
                        seconds=measured.seconds,
                    )

    correctness = measured.correctness
    speedup = measured.speedup if correctness is True else None
    validation = {
        "correctness": {True: "pass", False: "fail"}.get(correctness, "unknown"),
        "validation_status": (
            "accepted"
            if correctness is True and speedup is not None and speedup > 1.0
            else "rejected"
            if correctness is False or speedup is not None
            else "unknown"
        ),
        "per_case": measured.cases,
        "speedup_weighted": speedup,
        "parity_speedup": parity.speedup,
        "timing_receipt": {
            "harness": str(harness),
            "remeasured_by": "quant_perf",
            "returncode": measured.returncode,
            "seconds": measured.seconds,
            "parity_seconds": parity.seconds,
        },
        "notes": measured.notes,
        "error": measured.error,
    }
    status = {
        "completed": "success" if patch else "no_patch",
        "timed_out": "timeout_salvage" if patch else "timeout_no_patch",
        "error": "sdk_error",
    }[execution_status]
    if workload_violation:
        status = "workload_unaligned"
    logger.info(
        "Claude Code on %s: %s after %.0fs, correctness=%s, speedup=%s, parity=%s, discarded=%d",
        kernel_rel,
        status,
        elapsed,
        correctness,
        speedup,
        parity.speedup,
        len(discarded),
    )
    report: dict[str, Any] = {
        "best_patch": patch,
        "patch_sha256": _sha256(Path(patch)) if patch else "",
        "verified_speedup": speedup,
        "director_status": validation["validation_status"] if validation["validation_status"] != "unknown" else None,
        "micro_speedup_source": MICRO_SPEEDUP_SOURCE if measured.cases else "unverified_patch",
        "round_evaluation": {
            "correctness": {"success": correctness, "source": MICRO_SPEEDUP_SOURCE, "result": validation}
        },
        "final": True,
        "watchdog_status": status,
        "execution_status": execution_status,
        "timed_out": execution_status == "timed_out",
        "error": error or measured.error,
        "eval_dir": str(scratch),
        "workspace_dir": str(repo),
        "usage_persisted": usage.persisted,
        "optimizer": "claude",
        "model": model,
        "effort": effort,
        "discarded_changes": discarded,
        "baseline_intact": baseline_intact,
        "agent_summary": summary,
        "approach_summary": str(summary.get("summary") or f"claude {execution_status} ({elapsed:.0f}s)")[:2000],
    }
    if workload_violation:
        # The same rejection GEAK's kernel workflow reports for a workload its harness did not reproduce.
        report.update(
            best_patch="",
            patch_sha256="",
            rejected_patch=patch,
            micro_speedup_source="invalid_workload",
            approach_summary=workload_violation,
        )
    if session_dir:
        append_llm_call(
            session_dir,
            call_type="kernel_optimization",
            invocation_id=usage.invocation_id,
            model=model,
            effort=effort,
            round_id=0,
            prompt=prompt,
            output=text,
            outcome=status,
            knowledge_ids=knowledge_ids,
            reported_models=list(final_event.get("modelUsage") or {}) if final_event.get("type") == "result" else None,
        )
    return report
