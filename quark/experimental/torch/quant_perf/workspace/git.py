#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared git helper utilities used by orchestration and repair."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic


def find_git_root(path: Path | None) -> Path | None:
    """Return the nearest parent Git worktree, accepting either files or directories."""
    if path is None:
        return None
    current = path.resolve()
    if current.is_file():
        current = current.parent
    return next((candidate for candidate in (current, *current.parents) if (candidate / ".git").exists()), None)


def get_current_branch(repo: str) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def get_head_sha(repo: str) -> str:
    """Current HEAD commit SHA (no new commit created). Used as the revert
    point for the greedy per-patch apply/validate loop."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def source_only_git_env(repo: str, source_dir: str, run_dir: str) -> dict[str, str]:
    """Keep generated files out of Git diffs in copies of an existing source tree.

    Freeze the inventory at HEAD before optimization, not at the mutable index.
    Files remain available to builds; this only controls automatic Git staging.
    Explicit additions still require the caller's normal patch validation.
    """
    source_root = Path(source_dir).resolve()
    relative_dir = source_root.relative_to(Path(repo).resolve())
    baseline = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    inventory = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "-z", baseline, "--", f":(literal){relative_dir}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    paths = [Path(name).relative_to(relative_dir).as_posix() for name in inventory.split("\0") if name]
    if not paths or any("\n" in name or "\r" in name for name in paths):
        raise ValueError("Source-only Git capture requires a nonempty, line-safe committed file inventory")
    # Ignore new files while traversing every directory to admit original files.
    patterns = ["*", "!*/", *("!/" + re.sub(r"([\\*?\[\] ])", r"\\\1", name) for name in paths)]
    excludes = Path(run_dir).resolve() / "source-only.gitignore"
    excludes.parent.mkdir(parents=True, exist_ok=True)
    excludes.write_text(f"# Source baseline: {baseline}\n" + "\n".join(patterns) + "\n")
    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    env = {
        name: os.environ[name]
        for index in range(count)
        for name in (f"GIT_CONFIG_KEY_{index}", f"GIT_CONFIG_VALUE_{index}")
    }
    env.update(
        GIT_CONFIG_COUNT=str(count + 1),
        **{f"GIT_CONFIG_KEY_{count}": "core.excludesFile", f"GIT_CONFIG_VALUE_{count}": str(excludes)},
    )
    return env


def worktree_dirty(repo: str, pathspec: str = "") -> bool:
    """True if the working tree has any changes (tracked or untracked) under
    `pathspec` (whole repo if empty). Used to detect GEAK's in-place pollution."""
    cmd = ["git", "status", "--porcelain"]
    if pathspec:
        cmd.append(pathspec)
    result = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    return bool(result.stdout.strip())


def clean_untracked(repo: str, pathspec: str = "") -> None:
    """Remove untracked files/dirs (git clean -fd), scoped to `pathspec` when
    given. `git reset --hard` restores tracked files but never removes untracked
    ones (e.g. hipify-generated headers), so this complements it."""
    cmd = ["git", "clean", "-fd"]
    if pathspec:
        cmd.append(pathspec)
    subprocess.run(cmd, cwd=repo, capture_output=True, text=True)


def commit_changes(repo: str, message: str) -> bool:
    """Stage all changes and commit. Returns True if commit succeeded."""
    subprocess.run(["git", "add", "-A"], cwd=repo, capture_output=True)
    result = subprocess.run(
        ["git", "commit", "-m", message],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def commit_selected_changes(
    repo: str,
    paths: list[str] | tuple[str, ...],
    message: str,
    *,
    diagnostic_path: str | Path | None = None,
    automation_identity: bool = False,
) -> bool:
    """Save selected paths, preserving unrelated index entries and diagnostics."""
    result = save_selected_changes(
        repo, paths, message, automation_identity=automation_identity, diagnostic_path=diagnostic_path
    )
    return result.success


@dataclass
class SourceSaveResult:
    """Separate a source-save failure from candidate quality or performance."""

    success: bool = False
    committed: bool = False
    index_synchronized: bool = False
    failure_step: str = ""
    head_before: str = ""
    head_after: str = ""
    selected_paths: list[str] = field(default_factory=list)
    commands: list[dict[str, Any]] = field(default_factory=list)
    expected_tree: str = ""
    commit_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def save_selected_changes(
    repo: str,
    paths: list[str] | tuple[str, ...],
    message: str,
    *,
    automation_identity: bool = False,
    diagnostic_path: str | Path | None = None,
) -> SourceSaveResult:
    """Use a private index and retain every native Git command's result.

    Automation identity is command-scoped and must only be requested for an
    owned integration worktree. It changes no user/global Git configuration.
    Failure leaves candidate bytes and the real index available for diagnosis.
    """
    selected = list(dict.fromkeys(path for path in paths if path))
    result = SourceSaveResult(selected_paths=selected, commit_message=message)

    def persist() -> None:
        if diagnostic_path is not None:
            write_json_atomic(Path(diagnostic_path), result.to_dict())

    if not selected or any(
        Path(path).is_absolute()
        or ".." in Path(path).parts
        or not Path(path).parts
        or Path(path).parts[0] == ".git"
        or (Path(repo) / path).is_dir()
        for path in selected
    ):
        result.failure_step = "invalid_selected_paths"
        return result
    prefix = ["git"]
    if automation_identity:
        prefix += ["-c", "user.name=Quark Quant-Perf", "-c", "user.email=quant-perf@localhost"]

    def run(step: str, args: list[str], env: dict[str, str], expected: int = 0) -> subprocess.CompletedProcess[str]:
        started = datetime.now(UTC).isoformat()
        process = subprocess.run(prefix + args, cwd=repo, env=env, capture_output=True, text=True)
        result.commands.append(
            {
                "step": step,
                "argv": prefix + args,
                "cwd": str(Path(repo).resolve()),
                "started_at": started,
                "finished_at": datetime.now(UTC).isoformat(),
                "returncode": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr,
            }
        )
        if process.returncode != expected:
            result.failure_step = step
        persist()
        return process

    environment = dict(os.environ)
    head = run("head_before", ["rev-parse", "HEAD"], environment)
    if result.failure_step:
        return result
    result.head_before = head.stdout.strip()
    persist()
    with tempfile.TemporaryDirectory(prefix="quant-perf-index-") as temporary:
        private_environment = {**environment, "GIT_INDEX_FILE": str(Path(temporary) / "index")}
        for step, args, expected in (
            ("read_tree", ["read-tree", "HEAD"], 0),
            ("stage_selected", ["--literal-pathspecs", "add", "--", *selected], 0),
            ("check_selected_diff", ["--literal-pathspecs", "diff", "--cached", "--quiet", "--", *selected], 1),
        ):
            run(step, args, private_environment, expected)
            if result.failure_step:
                return result
        expected_tree = run("expected_tree", ["write-tree"], private_environment).stdout.strip()
        if result.failure_step:
            return result
        result.expected_tree = expected_tree
        persist()
        run("commit", ["commit", "-m", message], private_environment)
        if result.failure_step:
            return result
        result.committed = True
        persist()
    result.head_after = run("head_after", ["rev-parse", "HEAD"], environment).stdout.strip()
    if not result.failure_step:
        actual_tree = run("committed_tree", ["rev-parse", "HEAD^{tree}"], environment).stdout.strip()
        if actual_tree != expected_tree:
            result.failure_step = "committed_tree_mismatch"
    if not result.failure_step:
        # Align only the saved entries; unrelated staged content stays staged.
        run("update_selected_index", ["--literal-pathspecs", "reset", "--quiet", "HEAD", "--", *selected], environment)
        result.index_synchronized = not result.failure_step
    result.success = not result.failure_step and result.head_after != result.head_before
    persist()
    return result


@dataclass(frozen=True)
class CommitResult:
    step: str
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def success(self) -> bool:
        return self.step == "commit" and self.returncode == 0

    @property
    def diagnostic(self) -> str:
        return f"git {self.step} returned {self.returncode}\nstdout:\n{self.stdout}\nstderr:\n{self.stderr}"


def commit_selected_changes_result(repo: str, paths: list[str] | tuple[str, ...], message: str) -> CommitResult:
    """Preserve commit/check diagnostics without changing the boolean caller API."""
    selected = tuple(dict.fromkeys(path for path in paths if path))
    if not selected:
        return CommitResult("select", 1, stderr="No source paths selected")
    steps = (
        ("reset", ["reset", "--quiet"], 0),
        ("add", ["--literal-pathspecs", "add", "--", *selected], 0),
        ("diff", ["--literal-pathspecs", "diff", "--cached", "--quiet", "--", *selected], 1),
        ("commit", ["commit", "-m", message], 0),
    )
    for step, args, expected in steps:
        result = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
        diagnostic = CommitResult(step, result.returncode, result.stdout, result.stderr)
        if result.returncode != expected:
            return diagnostic
    return diagnostic


def has_uncommitted_changes(repo: str) -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def commit_baseline(repo: str, message: str) -> str:
    """Freeze the current working tree (all changes) into a baseline commit and
    return its SHA. Used by repair to establish a rollback point that INCLUDES any
    base fixes already applied to the repo, so per-round reset only discards the
    agent's own trial changes -- never the base fixes Quark Quant-Perf depends on.
    Uses --allow-empty so a clean tree still yields a valid baseline SHA."""
    subprocess.run(["git", "add", "-A"], cwd=repo, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", message, "--allow-empty"],
        cwd=repo,
        capture_output=True,
    )
    r = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


def reset_hard_to(repo: str, sha: str) -> None:
    """Hard-reset to a specific commit and remove untracked files. Unlike
    `git checkout -- .` (which reverts to repo HEAD and cannot preserve an
    intermediate baseline), this rolls the tree back to exactly `sha`,
    keeping everything committed at or before that point intact."""
    subprocess.run(["git", "reset", "--hard", sha], cwd=repo, capture_output=True)
    subprocess.run(["git", "clean", "-fd"], cwd=repo, capture_output=True)


def apply_patch(repo: str, patch_path: str, check_only: bool = False) -> bool:
    cmd = ["git", "apply"]
    if check_only:
        cmd.append("--check")
    cmd.append(patch_path)
    result = subprocess.run(cmd, cwd=repo, capture_output=True)
    return result.returncode == 0


def cherry_pick_commits(repo: str, commits: tuple[str, ...]) -> bool:
    result = subprocess.run(
        ["git", "cherry-pick", *commits],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return True
    subprocess.run(
        ["git", "cherry-pick", "--abort"],
        cwd=repo,
        capture_output=True,
    )
    return False
