#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec
from quark.experimental.torch.quant_perf.workspace.git import commit_selected_changes
from quark.experimental.torch.quant_perf.workspace.manager import (
    RepoWorkspaceManager,
    WorkspaceError,
)

from ..testing import init_git_repo
from ..testing import run_git as _git


def _repo(tmp_path: Path) -> Path:
    return init_git_repo(tmp_path / "repo", {"kernel.py": "VALUE = 1\n"})


def _ckpt() -> SimpleNamespace:
    return SimpleNamespace(
        state={"repo_workspaces": {}, "transient_resources": [], "cleanup": {}},
        save=lambda: None,
    )


def _manager(tmp_path: Path, ckpt=None) -> RepoWorkspaceManager:
    return RepoWorkspaceManager(
        session_dir=tmp_path / "session",
        session_id="session-12345678",
        ckpt=ckpt or _ckpt(),
        root_dir=tmp_path / "owned",
    )


def test_prepare_rejects_dirty_source_repo(tmp_path):
    repo = _repo(tmp_path)
    (repo / "local.txt").write_text("uncommitted\n")

    with pytest.raises(WorkspaceError, match="dirty"):
        _manager(tmp_path).prepare("framework", repo)

    assert _git(repo, "branch", "--show-current") == "main"
    assert (repo / "local.txt").read_text() == "uncommitted\n"


def test_framework_replacement_preserves_kernel_history_and_owned_cleanup(tmp_path):
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    framework = manager.prepare("framework", _repo(tmp_path / "original"))
    kernel = manager.prepare("kernel", _repo(tmp_path / "kernel"))
    records = ckpt.state["repo_workspaces"]
    records["framework-history-0"] = records.pop("framework")
    replacement = manager.prepare("framework", _repo(tmp_path / "released"))
    assert replacement.integration_path == manager.root_dir / "framework/gen-1/integration/worktree"
    restored = _manager(tmp_path, ckpt)
    assert restored.prepare("kernel", kernel.source_repo).integration_path == kernel.integration_path
    assert framework.integration_path.is_dir()
    restored.cleanup_terminal()
    assert ckpt.state["cleanup"]["status"] == "complete"
    assert not ckpt.state["cleanup"]["errors"]
    assert all(not Path(record["integration_path"]).exists() for record in records.values())


@pytest.mark.parametrize("marker_matches", [False, True])
def test_legacy_workspace_root_preserves_ownership_and_removed_history(tmp_path, marker_matches):
    from quark.experimental.torch.quant_perf.orchestration.orchestrator import Orchestrator

    spec = Spec(
        model_dir="original",
        base_model="original",
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=128,
        osl=128,
        quant_strategy=None,
        session_dir=str(tmp_path / "session"),
    )
    ckpt = Checkpoint.fresh(spec)
    root = Path(spec.session_dir) / "workspaces/managed"
    manager = RepoWorkspaceManager(
        session_dir=spec.session_dir, session_id=ckpt.state["session_id"], ckpt=ckpt, root_dir=root
    )
    workspace = manager.prepare("framework", _repo(tmp_path))
    ckpt.state["repo_workspaces"]["framework-history-0"] = {
        "integration_path": str(root / "removed/worktree"),
        "status": "removed",
    }
    ckpt.state["workspace_root"] = str(root / "compatible-1")
    if not marker_matches:
        marker = workspace.integration_path.parent / ".quark-quant-perf-owned.json"
        data = json.loads(marker.read_text())
        marker.write_text(json.dumps({**data, "session_id": "other-session"}))
        with pytest.raises(WorkspaceError, match="ownership session mismatch"):
            Orchestrator._workspace_root(spec, ckpt)
    else:
        assert Orchestrator._workspace_root(spec, ckpt) == root


def test_vllm_worktrees_preserve_build_outputs_without_sharing_writable_files(tmp_path):
    repo = init_git_repo(
        tmp_path / "repo",
        {"vllm/__init__.py": "", ".gitignore": "*.so\n_version.py\nnotes.txt\n"},
    )
    installed_binary = tmp_path / "installed_C.so"
    installed_binary.write_bytes(b"\x7fELFcompiled-vllm")
    (repo / "vllm/_C.abi3.so").symlink_to(installed_binary)
    (repo / "vllm/_version.py").write_text("__version__ = '0.25.0'\n")
    (repo / "vllm/notes.txt").write_text("unrelated local file\n")
    for folder in ("vllm_flash_attn", "build", "__pycache__"):
        (repo / "vllm" / folder).mkdir()
        (repo / "vllm" / folder / "nested.so").write_bytes(b"nested extension")
    manager = _manager(tmp_path)

    def check_outputs(worktree):
        binary = worktree / "vllm/_C.abi3.so"
        assert binary.is_file()
        assert not binary.is_symlink()
        assert binary.read_bytes() == installed_binary.read_bytes()
        assert (worktree / "vllm/_version.py").read_text() == "__version__ = '0.25.0'\n"
        assert not (worktree / "vllm/notes.txt").exists()
        assert (worktree / "vllm/vllm_flash_attn/nested.so").read_bytes() == b"nested extension"
        assert not (worktree / "vllm/build").exists()
        assert not (worktree / "vllm/__pycache__").exists()

    integration = manager.prepare("framework", repo)
    check_outputs(integration.integration_path)
    with manager.candidate("framework", "kernel-test") as candidate:
        check_outputs(candidate.path)
        (candidate.path / "vllm/_C.abi3.so").write_bytes(b"rebuilt-candidate")
    check_outputs(integration.integration_path)
    _git(repo, "worktree", "remove", "--force", str(integration.integration_path))
    check_outputs(manager.prepare("framework", repo).integration_path)
    assert installed_binary.read_bytes() == b"\x7fELFcompiled-vllm"
    assert _git(repo, "status", "--porcelain") == ""


@pytest.fixture
def vllm_repo(tmp_path):
    repo = init_git_repo(
        tmp_path / "repo",
        {"vllm/__init__.py": "", "vllm/envs.py": "VALUE = 1\n", ".gitignore": "*.so\n_version.py\n"},
    )
    (repo / "vllm/_C.so").write_bytes(b"original extension")
    (repo / "vllm/_version.py").write_text("__version__ = '0.25.0'\n")
    return repo


@pytest.mark.parametrize(
    "changed_path,compatible",
    [
        ("README.md", True),
        ("benchmarks/README.md", True),
        ("vllm/layer.py", True),
        ("vllm/layer.pyi", True),
        ("vllm/envs.py", False),
        ("csrc/kernel.cu", False),
        ("csrc/generate.py", False),
        ("cmake/hipify.py", False),
        ("tools/build_deepgemm_C.py", False),
        ("setup.py", False),
        ("unknown.toml", False),
    ],
)
def test_vllm_resume_checks_content_when_outputs_are_missing(tmp_path, vllm_repo, changed_path, compatible):
    manager = _manager(tmp_path)
    worktree = manager.prepare("framework", vllm_repo).integration_path
    (worktree / "vllm/_C.so").unlink()
    changed = vllm_repo / changed_path
    changed.parent.mkdir(parents=True, exist_ok=True)
    changed.write_text("new source revision\n")
    _git(vllm_repo, "add", changed_path)
    _git(vllm_repo, "commit", "-m", "advance source")

    if compatible:
        manager.prepare("framework", vllm_repo)
        assert (worktree / "vllm/_C.so").read_bytes() == b"original extension"
    else:
        with pytest.raises(WorkspaceError, match="matching.*build artifacts"):
            manager.prepare("framework", vllm_repo)
        assert not (worktree / "vllm/_C.so").exists()


def test_vllm_reuse_rejects_uncommitted_source_changes(tmp_path, vllm_repo):
    manager = _manager(tmp_path)
    worktree = manager.prepare("framework", vllm_repo).integration_path
    (worktree / "vllm/_C.so").unlink()
    (worktree / "vllm/envs.py").write_text("# uncommitted build input change\n")
    _git(worktree, "add", "vllm/envs.py")

    with pytest.raises(WorkspaceError, match="matching.*build artifacts"):
        manager.prepare("framework", vllm_repo)
    assert not (worktree / "vllm/_C.so").exists()


@pytest.mark.parametrize("commit_source", [False, True])
def test_vllm_resume_preserves_existing_outputs_after_source_changes(tmp_path, vllm_repo, commit_source):
    manager = _manager(tmp_path)
    worktree = manager.prepare("framework", vllm_repo).integration_path
    binary = worktree / "vllm/_C.so"
    binary.write_bytes(b"rebuilt in worktree")
    if commit_source:
        (vllm_repo / "vllm/envs.py").write_text("# a different build configuration\n")
        _git(vllm_repo, "commit", "-am", "advance source")
    (vllm_repo / "vllm/new.so").write_bytes(b"new source extension")

    manager.prepare("framework", vllm_repo)
    assert binary.read_bytes() == b"rebuilt in worktree"
    with manager.candidate("framework", "resume") as candidate:
        assert (candidate.path / "vllm/_C.so").read_bytes() == b"rebuilt in worktree"
        assert not (candidate.path / "vllm/new.so").exists()
    assert not (worktree / "vllm/new.so").exists()


def test_vllm_recreated_worktree_keeps_manifest_and_runtime_patch(tmp_path, vllm_repo):
    manager = _manager(tmp_path)
    workspace = manager.prepare("framework", vllm_repo)
    original_outputs = ["vllm/_C.so", "vllm/_version.py"]
    assert manager.ckpt.state["repo_workspaces"]["framework"]["build_outputs"] == original_outputs
    (workspace.integration_path / "vllm/__init__.py").write_text("# retained runtime optimization\n")
    _git(workspace.integration_path, "commit", "-am", "retain runtime optimization")
    manager.cleanup_terminal()
    (vllm_repo / "vllm/new.so").write_bytes(b"later extension")

    resumed = manager.prepare("framework", vllm_repo).integration_path
    assert (resumed / "vllm/__init__.py").read_text() == "# retained runtime optimization\n"
    assert (resumed / "vllm/_C.so").read_bytes() == b"original extension"
    assert not (resumed / "vllm/new.so").exists()
    assert manager.ckpt.state["repo_workspaces"]["framework"]["build_outputs"] == original_outputs


@pytest.mark.parametrize("has_outputs", [False, True])
def test_vllm_legacy_shared_records_initialize_manifest_once(tmp_path, vllm_repo, has_outputs):
    if not has_outputs:
        (vllm_repo / "vllm/_C.so").unlink()
        (vllm_repo / "vllm/_version.py").unlink()
    manager = _manager(tmp_path)
    workspace = manager.prepare("framework", vllm_repo)
    manager.prepare("kernel", vllm_repo)
    records = manager.ckpt.state["repo_workspaces"]
    for record in records.values():
        record.pop("build_outputs", None)
    manager.prepare("framework", vllm_repo)
    expected = ["vllm/_C.so", "vllm/_version.py"] if has_outputs else []
    assert all(record["build_outputs"] == expected for record in records.values())
    (vllm_repo / "vllm/new.so").write_bytes(b"later source extension")
    (workspace.integration_path / "vllm/rebuilt.so").write_bytes(b"session rebuild")
    manager.prepare("kernel", vllm_repo)
    with manager.candidate("kernel", "shared") as candidate:
        assert not (candidate.path / "vllm/new.so").exists()
        assert (candidate.path / "vllm/rebuilt.so").read_bytes() == b"session rebuild"
    assert all(record["build_outputs"] == expected for record in records.values())


@pytest.mark.parametrize("kind", ["directory", "dangling_link"])
def test_vllm_resume_rejects_invalid_artifact_paths(tmp_path, vllm_repo, kind):
    manager = _manager(tmp_path)
    worktree = manager.prepare("framework", vllm_repo).integration_path
    binary = worktree / "vllm/_C.so"
    binary.unlink()
    if kind == "directory":
        binary.mkdir()
    else:
        binary.symlink_to(tmp_path / "missing.so")

    with pytest.raises(WorkspaceError, match="not a file"):
        manager.prepare("framework", vllm_repo)
    assert binary.is_dir() if kind == "directory" else binary.is_symlink()


@pytest.mark.parametrize("legacy", [False, True])
def test_vllm_failed_copy_leaves_no_partial_output(tmp_path, vllm_repo, monkeypatch, legacy):
    from quark.experimental.torch.quant_perf.workspace import manager as implementation

    manager = _manager(tmp_path)
    worktree = manager.prepare("framework", vllm_repo).integration_path
    binary = worktree / "vllm/_C.so"
    binary.unlink()
    record = manager.ckpt.state["repo_workspaces"]["framework"]
    if legacy:
        record.pop("build_outputs", None)

    def fail_copy(source, target):
        Path(target).write_bytes(b"partial extension")
        raise OSError("copy interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(implementation.shutil, "copy2", fail_copy)
        with pytest.raises(WorkspaceError, match="copy interrupted"):
            manager.prepare("framework", vllm_repo)
    assert not binary.exists()
    assert ("build_outputs" in record) is not legacy
    assert not list(worktree.rglob(".quark-build-*"))
    manager.prepare("framework", vllm_repo)
    assert binary.read_bytes() == b"original extension"
    assert record["build_outputs"] == ["vllm/_C.so", "vllm/_version.py"]


def test_vllm_reuse_does_not_write_through_directory_symlinks(tmp_path, vllm_repo):
    manager = _manager(tmp_path)
    (vllm_repo / "vllm/nested").mkdir()
    (vllm_repo / "vllm/nested/extension.so").write_bytes(b"nested extension")
    worktree = manager.prepare("framework", vllm_repo).integration_path
    outside = tmp_path / "outside"
    outside.mkdir()
    (worktree / "vllm/nested/extension.so").unlink()
    (worktree / "vllm/nested").rmdir()
    (worktree / "vllm/nested").symlink_to(outside, target_is_directory=True)

    with pytest.raises(WorkspaceError, match="outside.*worktree"):
        manager.prepare("framework", vllm_repo)
    assert not (outside / "extension.so").exists()


def test_commit_selected_changes_excludes_unrelated_files(tmp_path):
    repo = _repo(tmp_path)
    (repo / "kernel.py").write_text("VALUE = 2\n")
    unrelated = repo / "profile.log"
    unrelated.write_text("temporary profiling output\n")

    committed = commit_selected_changes(
        str(repo),
        ["kernel.py"],
        "Retain selected kernel source",
    )

    assert committed
    assert _git(repo, "show", "--name-only", "--format=") == "kernel.py"
    assert _git(repo, "status", "--porcelain") == "?? profile.log"


def test_commit_diagnostics_create_nested_directory(tmp_path):
    repo = _repo(tmp_path)
    (repo / "kernel.py").write_text("VALUE = 2\n")
    diagnostic = tmp_path / "session/retention/saves/1.json"

    assert commit_selected_changes(str(repo), ["kernel.py"], "retain", diagnostic_path=diagnostic)

    saved = json.loads(diagnostic.read_text())
    assert saved["success"] and saved["committed"] and saved["index_synchronized"]
    assert saved["head_after"] == _git(repo, "rev-parse", "HEAD")
    assert saved["commands"][0]["step"] == "head_before"
    assert any(command["step"] == "commit" for command in saved["commands"])


def test_unwritable_diagnostics_fail_before_saving_source(tmp_path):
    repo = _repo(tmp_path)
    baseline = _git(repo, "rev-parse", "HEAD")
    (repo / "kernel.py").write_text("VALUE = 2\n")
    before = _git(repo, "status", "--porcelain")
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory\n")

    with pytest.raises(FileExistsError):
        commit_selected_changes(str(repo), ["kernel.py"], "retain", diagnostic_path=blocked / "1.json")

    assert _git(repo, "rev-parse", "HEAD") == baseline
    assert _git(repo, "status", "--porcelain") == before
    assert (repo / "kernel.py").read_text() == "VALUE = 2\n"


def _unrecorded_kernel_save(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    workspace = manager.prepare("framework", repo)
    worktree = workspace.integration_path
    (worktree / "kernel.py").write_text("VALUE = 2\n")
    patch = manager.session_dir / "geak/artifacts/final_patch.diff"
    patch.parent.mkdir(parents=True)
    patch.write_text(_git(worktree, "diff", "--binary") + "\n")
    (patch.parent / "result.json").write_text(
        json.dumps({"patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest()})
    )
    _git(worktree, "commit", "-am", "Quark Quant-Perf kernel patch (retained, gain 1.000->1.033x)")
    saved = _git(worktree, "rev-parse", "HEAD")
    manager.ckpt.state.update(
        stage="perfopt",
        geak_patches=[
            {
                "status": "candidate",
                "kernel_sig": "kernel-candidate",
                "kernel_repo": str(worktree),
                "best_patch": str(patch),
                "patch_changed_files": ["kernel.py"],
                "patch_requires_rebuild": False,
            }
        ],
    )
    return manager, workspace, patch, saved


def test_unrecorded_kernel_save_restores_baseline_and_preserves_backup(tmp_path):
    manager, workspace, patch, saved = _unrecorded_kernel_save(tmp_path)
    worktree = workspace.integration_path
    (worktree / "notes.txt").write_text("preserve untracked work\n")

    manager.recover_unrecorded_kernel_saves()

    assert _git(worktree, "rev-parse", "HEAD") == workspace.base_sha
    assert (worktree / "kernel.py").read_text() == "VALUE = 1\n"
    assert (worktree / "notes.txt").read_text() == "preserve untracked work\n"
    recovery = manager.ckpt.state["source_save_recoveries"][0]
    assert _git(worktree, "rev-parse", recovery["backup_ref"]) == saved
    assert recovery["patch_sha256"] == hashlib.sha256(patch.read_bytes()).hexdigest()
    assert recovery["status"] == "awaiting_revalidation"
    assert not manager.ckpt.state.get("retention_stack")
    assert not manager.ckpt.state.get("retain_trials")
    manager.recover_unrecorded_kernel_saves()
    assert manager.ckpt.state["source_save_recoveries"] == [recovery]


@pytest.mark.parametrize("change", ["dirty", "wrong_patch", "unrecorded_file", "changed_patch_hash"])
def test_unrecorded_kernel_recovery_preserves_unknown_changes(tmp_path, change):
    manager, workspace, patch, _ = _unrecorded_kernel_save(tmp_path)
    worktree = workspace.integration_path
    if change in {"dirty", "wrong_patch"}:
        (worktree / "kernel.py").write_text("VALUE = 3\n")
        if change == "wrong_patch":
            _git(worktree, "commit", "--amend", "-a", "--no-edit")
    elif change == "unrecorded_file":
        (worktree / "extra.py").write_text("unrecorded production change\n")
        _git(worktree, "add", "extra.py")
        _git(worktree, "commit", "--amend", "--no-edit")
    else:
        patch.write_text(patch.read_text() + "changed evidence\n")
    head = _git(worktree, "rev-parse", "HEAD")
    content = (worktree / "kernel.py").read_bytes()

    with pytest.raises(WorkspaceError, match="unknown|differs|matching|intact"):
        manager.recover_unrecorded_kernel_saves()

    assert _git(worktree, "rev-parse", "HEAD") == head
    assert (worktree / "kernel.py").read_bytes() == content
    assert not manager.ckpt.state.get("source_save_recoveries")


def test_recorded_kernel_stack_is_not_recovered_as_unrecorded(tmp_path):
    manager, workspace, _, saved = _unrecorded_kernel_save(tmp_path)
    manager.ckpt.state["retention_stack"] = [{"active": True, "repo_after_sha": saved}]

    manager.recover_unrecorded_kernel_saves()

    assert _git(workspace.integration_path, "rev-parse", "HEAD") == saved
    assert not manager.ckpt.state.get("source_save_recoveries")


def test_unrecorded_kernel_recovery_requires_owned_worktree(tmp_path):
    manager, workspace, _, saved = _unrecorded_kernel_save(tmp_path)
    (workspace.integration_path.parent / ".quark-quant-perf-owned.json").unlink()

    with pytest.raises(WorkspaceError, match="ownership marker"):
        manager.recover_unrecorded_kernel_saves()

    assert _git(workspace.integration_path, "rev-parse", "HEAD") == saved


def test_prepare_ignores_untracked_codex_runtime_metadata(tmp_path):
    repo = _repo(tmp_path)
    (repo / ".codex").mkdir()
    (repo / ".codex" / "state.sqlite").write_text("runtime")

    workspace = _manager(tmp_path).prepare("framework", repo)

    assert workspace.integration_path.is_dir()
    assert (repo / ".codex" / "state.sqlite").read_text() == "runtime"


def test_prepare_allows_dirty_files_inside_clean_submodule(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    child = tmp_path / "child"
    child.mkdir()
    _git(child, "init", "-b", "main")
    _git(child, "config", "user.email", "test@example.com")
    _git(child, "config", "user.name", "Test User")
    (child / "tracked.txt").write_text("tracked\n")
    _git(child, "add", "tracked.txt")
    _git(child, "commit", "-m", "child")

    repo = _repo(tmp_path)
    subprocess.run(
        [
            "git",
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            str(child),
            "deps/child",
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "commit", "-am", "add submodule")
    (repo / "deps" / "child" / "generated.tmp").write_text("generated\n")

    workspace = _manager(tmp_path).prepare("framework", repo)

    assert workspace.integration_path.is_dir()
    assert (repo / "deps" / "child" / "generated.tmp").is_file()


def test_resumed_prepare_restores_missing_submodules(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    child = init_git_repo(tmp_path / "child", {"tracked.txt": "tracked\n"})
    repo = _repo(tmp_path)
    subprocess.run(
        ["git", "-c", "protocol.file.allow=always", "submodule", "add", str(child), "deps/child"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    _git(repo, "commit", "-am", "add submodule")
    ckpt = _ckpt()
    workspace = _manager(tmp_path, ckpt).prepare("framework", repo)
    _git(workspace.integration_path, "submodule", "deinit", "-f", "deps/child")
    assert not (workspace.integration_path / "deps" / "child" / "tracked.txt").exists()

    resumed = _manager(tmp_path, ckpt).prepare("framework", repo)

    assert resumed.integration_path == workspace.integration_path
    assert (resumed.integration_path / "deps" / "child" / "tracked.txt").read_text() == "tracked\n"


def test_prepare_failure_removes_partial_worktree_and_branch(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    manager._init_submodules = lambda _path: (_ for _ in ()).throw(RuntimeError("submodule setup failed"))

    with pytest.raises(RuntimeError, match="submodule setup failed"):
        manager.prepare("framework", repo)

    assert "quark-quant-perf-session" not in _git(repo, "branch", "--format=%(refname:short)")
    assert not manager.root_dir.exists()


def test_prepare_can_skip_eager_submodule_initialization(tmp_path):
    repo = _repo(tmp_path)
    (repo / ".gitmodules").write_text(
        '[submodule "deps/large"]\n\tpath = deps/large\n\turl = https://example.invalid/large.git\n'
    )
    _git(repo, "add", ".gitmodules")
    _git(repo, "commit", "-m", "declare submodule")
    manager = RepoWorkspaceManager(
        session_dir=tmp_path / "session",
        session_id="session-12345678",
        ckpt=_ckpt(),
        root_dir=tmp_path / "owned",
        init_submodules=False,
    )

    workspace = manager.prepare("kernel", repo)

    assert workspace.integration_path.is_dir()
    assert not (workspace.integration_path / "deps" / "large").exists()


def test_prepare_integration_worktree_keeps_source_repo_unchanged(tmp_path):
    repo = _repo(tmp_path)
    base = _git(repo, "rev-parse", "HEAD")
    manager = _manager(tmp_path)

    workspace = manager.prepare("framework", repo)

    assert workspace.source_repo == repo.resolve()
    assert workspace.integration_path.is_dir()
    assert workspace.base_sha == base
    assert workspace.work_branch == "quark-quant-perf-session"
    assert _git(repo, "branch", "--show-current") == "main"
    assert _git(workspace.integration_path, "branch", "--show-current") == "quark-quant-perf-session"
    assert _git(workspace.integration_path, "status", "--porcelain") == ""
    marker = json.loads((workspace.integration_path.parent / ".quark-quant-perf-owned.json").read_text())
    assert marker["session_id"] == "session-12345678"
    assert marker["resource_type"] == "integration_worktree"
    assert marker["owner_pid"] == os.getpid()


def test_same_source_repo_reuses_one_integration_worktree(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)

    framework = manager.prepare("framework", repo)
    kernel = manager.prepare("kernel", repo)

    assert kernel.integration_path == framework.integration_path
    assert kernel.work_branch == framework.work_branch


def test_candidate_worktree_is_isolated_and_removed_after_context(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)

    with manager.candidate("kernel", "moe-align") as candidate:
        assert candidate.path.is_dir()
        assert candidate.base_sha == _git(integration.integration_path, "rev-parse", "HEAD")
        (candidate.path / "kernel.py").write_text("VALUE = 2\n")
        assert (integration.integration_path / "kernel.py").read_text() == "VALUE = 1\n"
        candidate_path = candidate.path

    assert not candidate_path.exists()


def test_candidate_ignores_untracked_hipify_generated_headers(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    generated = integration.integration_path / "csrc" / "include" / "kernel_hip.h"
    generated.parent.mkdir(parents=True)
    generated.write_text("// !!! This is a file automatically generated by hipify!!!\n")

    with manager.candidate("kernel", "hipify-runtime-artifact") as candidate:
        assert candidate.path.is_dir()


def test_candidate_ignores_untracked_hipify_generated_hip_source(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    generated = integration.integration_path / "csrc" / "pybind" / "kernel.hip"
    generated.parent.mkdir(parents=True)
    generated.write_text("// !!! This is a file automatically generated by hipify!!!\n")

    with manager.candidate("kernel", "hipify-runtime-source") as candidate:
        assert candidate.path.is_dir()


def test_candidate_ignores_untracked_aiter_runtime_build_artifacts(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    generated_files = [
        integration.integration_path / "build" / "temp.linux" / "object.o",
        integration.integration_path / "aiter" / "jit" / "build" / "module" / "kernel.cpp",
        integration.integration_path / "aiter" / "jit" / "module_runtime.so",
        integration.integration_path / "aiter/jit/flydsl_cache/kernel_hash/gpu_hash.pkl",
        integration.integration_path / "aiter/jit/flydsl_cache/kernel_hash/gpu_hash.lock",
    ]
    for generated in generated_files:
        generated.parent.mkdir(parents=True, exist_ok=True)
        generated.write_text("runtime generated\n")

    with manager.candidate("kernel", "aiter-runtime-artifacts") as candidate:
        assert candidate.path.is_dir()
        assert (candidate.path / "kernel.py").read_text() == "VALUE = 1\n"

    assert all(generated.read_text() == "runtime generated\n" for generated in generated_files)


@pytest.mark.parametrize(
    ("relative_path", "tracked"),
    [
        ("aiter/jit/flydsl_cache/kernel_hash/kernel.py", False),
        ("aiter/jit/kernel_hash.pkl", False),
        ("csrc/flydsl_cache/kernel_hash/gpu_hash.pkl", False),
        ("aiter/jit/flydsl_cache/kernel_hash/gpu_hash.pkl", True),
    ],
)
def test_candidate_preserves_source_changes_near_flydsl_cache(tmp_path, relative_path, tracked):
    repo = (
        init_git_repo(tmp_path / "repo", {"kernel.py": "VALUE = 1\n", relative_path: "tracked data\n"})
        if tracked
        else _repo(tmp_path)
    )
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    source = integration.integration_path / relative_path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"user work")

    with pytest.raises(WorkspaceError, match="dirty before GEAK"):
        with manager.candidate("kernel", "source-change"):
            pass
    assert source.read_bytes() == b"user work"


def test_candidate_identifies_hipify_artifact_by_breadcrumb_not_filename(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    generated = integration.integration_path / "csrc" / "hip" / "generated.source"
    generated.parent.mkdir(parents=True)
    generated.write_text("// !!! This is a file automatically generated by hipify!!!\n")

    with manager.candidate("kernel", "hipify-renamed-artifact") as candidate:
        assert candidate.path.is_dir()


def test_candidate_rejects_untracked_hip_suffix_without_generated_marker(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    generated = integration.integration_path / "csrc" / "include" / "kernel_hip.h"
    generated.parent.mkdir(parents=True)
    generated.write_text("// manually authored source\n")

    with pytest.raises(WorkspaceError, match="dirty before GEAK"):
        with manager.candidate("kernel", "manual-hip-source"):
            pass


def test_execution_worktree_is_isolated_and_preserves_source(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)

    with manager.execution_worktree(
        "quantizer",
        repo,
        "direct-ptq",
    ) as worktree:
        worktree = Path(worktree)
        assert worktree.is_dir()
        (worktree / "generated.py").write_text("temporary\n")
        execution_path = worktree

    assert not execution_path.exists()
    assert not (repo / "generated.py").exists()
    assert _git(repo, "status", "--porcelain") == ""
    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"


def test_candidate_records_repair_intent(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    manager.prepare("framework", repo)

    with manager.candidate(
        "framework",
        "load-fix",
        intent="repair",
    ) as candidate:
        resource = ckpt.state["transient_resources"][0]
        assert candidate.intent == "repair"
        assert resource["intent"] == "repair"
        assert resource["candidate_id"] == "load-fix"


def test_transaction_opens_multiple_candidate_worktrees(tmp_path):
    framework_root = tmp_path / "framework"
    kernel_root = tmp_path / "kernel"
    framework_root.mkdir()
    kernel_root.mkdir()
    framework_repo = _repo(framework_root)
    kernel_repo = _repo(kernel_root)
    manager = _manager(tmp_path)
    manager.prepare("framework", framework_repo)
    manager.prepare("kernel", kernel_repo)

    with manager.transaction(
        intent="repair",
        candidate_id="cross-repo-fix",
        roles=("framework", "kernel"),
    ) as transaction:
        assert set(transaction.workspaces) == {"framework", "kernel"}
        assert transaction.workspaces["framework"].path.is_dir()
        assert transaction.workspaces["kernel"].path.is_dir()


def test_promote_candidate_applies_committed_change_to_integration(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("framework", repo)

    with manager.candidate(
        "framework",
        "load-fix",
        intent="repair",
    ) as candidate:
        (candidate.path / "kernel.py").write_text("VALUE = 7\n")
        _git(candidate.path, "add", "kernel.py")
        _git(candidate.path, "commit", "-m", "candidate repair")
        promoted = manager.promote_candidate(
            candidate,
            message="accepted repair",
        )

    assert promoted
    assert (integration.integration_path / "kernel.py").read_text() == "VALUE = 7\n"
    assert (repo / "kernel.py").read_text() == "VALUE = 1\n"


def test_promote_transaction_applies_all_repo_changes(tmp_path):
    framework_root = tmp_path / "framework"
    kernel_root = tmp_path / "kernel"
    framework_root.mkdir()
    kernel_root.mkdir()
    framework_repo = _repo(framework_root)
    kernel_repo = _repo(kernel_root)
    manager = _manager(tmp_path)
    framework = manager.prepare("framework", framework_repo)
    kernel = manager.prepare("kernel", kernel_repo)

    with manager.transaction(
        intent="repair",
        candidate_id="cross-repo",
        roles=("framework", "kernel"),
    ) as transaction:
        for role, value in (("framework", 8), ("kernel", 9)):
            candidate = transaction.workspaces[role]
            (candidate.path / "kernel.py").write_text(f"VALUE = {value}\n")
            _git(candidate.path, "add", "kernel.py")
            _git(candidate.path, "commit", "-m", role)
        promoted = manager.promote_transaction(
            transaction,
            message="accepted cross-repo repair",
        )

    assert promoted == ["framework", "kernel"]
    assert (framework.integration_path / "kernel.py").read_text() == "VALUE = 8\n"
    assert (kernel.integration_path / "kernel.py").read_text() == "VALUE = 9\n"


def test_candidate_worktree_is_removed_when_geak_raises(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    manager.prepare("kernel", repo)
    candidate_path = None

    with pytest.raises(RuntimeError, match="GEAK failed"), manager.candidate("kernel", "moe-align") as candidate:
        candidate_path = candidate.path
        raise RuntimeError("GEAK failed")

    assert candidate_path is not None
    assert not candidate_path.exists()


def test_candidate_busy_cleanup_preserves_outcome_and_can_retry(tmp_path, monkeypatch):
    import errno

    manager = _manager(tmp_path)
    manager.prepare("kernel", _repo(tmp_path))
    remove = manager._remove_worktree
    monkeypatch.setattr(manager, "_remove_worktree", lambda *_: (_ for _ in ()).throw(OSError(errno.EBUSY, "busy")))
    with pytest.raises(RuntimeError, match="repair failed"):
        with manager.candidate("kernel", "busy", intent="repair") as candidate:
            raise RuntimeError("repair failed")
    resource = manager.ckpt.state["transient_resources"][0]
    assert resource["cleanup_status"] == "failed"
    assert "busy" in resource["cleanup_error"]
    assert candidate.path.exists()
    assert (candidate.path.parent / ".quark-quant-perf-owned.json").is_file()
    monkeypatch.setattr(manager, "_remove_worktree", remove)
    manager.cleanup_terminal()
    assert not candidate.path.exists()
    assert not manager.ckpt.state["transient_resources"]


def test_candidate_reclaims_owned_stale_worktree(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    base_sha = _git(integration.integration_path, "rev-parse", "HEAD")
    path = manager.root_dir / "kernel" / "candidates" / "stale" / "worktree"
    path.parent.mkdir(parents=True)
    _git(
        integration.source_repo,
        "worktree",
        "add",
        "--detach",
        str(path),
        base_sha,
    )
    manager._marker(
        path,
        "candidate_worktree",
        source_repo=str(integration.source_repo),
        role="kernel",
        candidate_id="stale",
        base_sha=base_sha,
        owner_pid=99999999,
    )

    with manager.candidate("kernel", "stale") as candidate:
        assert candidate.path == path
        marker = json.loads((path.parent / ".quark-quant-perf-owned.json").read_text())
        assert marker["owner_pid"] == os.getpid()

    assert not path.exists()


def test_candidate_does_not_reclaim_live_owner(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    integration = manager.prepare("kernel", repo)
    base_sha = _git(integration.integration_path, "rev-parse", "HEAD")
    path = manager.root_dir / "kernel" / "candidates" / "active" / "worktree"
    path.parent.mkdir(parents=True)
    _git(
        integration.source_repo,
        "worktree",
        "add",
        "--detach",
        str(path),
        base_sha,
    )
    manager._marker(
        path,
        "candidate_worktree",
        source_repo=str(integration.source_repo),
        role="kernel",
        candidate_id="active",
        base_sha=base_sha,
        owner_pid=os.getpid(),
    )

    with pytest.raises(WorkspaceError, match="active owner"), manager.candidate("kernel", "active"):
        pass

    manager._remove_worktree(
        integration.source_repo,
        path,
        "candidate_worktree",
    )


def test_candidate_setup_failure_removes_partial_worktree(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    manager.prepare("kernel", repo)
    manager._init_submodules = lambda _path: (_ for _ in ()).throw(RuntimeError("submodule setup failed"))

    with pytest.raises(RuntimeError, match="submodule setup failed"), manager.candidate("kernel", "moe-align"):
        pass

    candidates = manager.root_dir / "kernel" / "candidates"
    assert not list(candidates.glob("*/worktree")) if candidates.exists() else True
    assert ckpt.state["transient_resources"] == []


def test_prepare_recreates_missing_integration_worktree_on_resume(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("framework", repo)
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(workspace.integration_path)],
        cwd=repo,
        check=True,
    )
    (workspace.integration_path.parent / ".quark-quant-perf-owned.json").unlink()

    resumed = _manager(tmp_path, ckpt).prepare("framework", repo)

    assert resumed.integration_path.is_dir()
    assert _git(resumed.integration_path, "branch", "--show-current") == resumed.work_branch


def test_prepare_recreates_incomplete_owned_integration_worktree_on_resume(
    tmp_path,
):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("framework", repo)
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(workspace.integration_path)],
        cwd=repo,
        check=True,
    )
    workspace.integration_path.mkdir()
    (workspace.integration_path / "runtime-cache").mkdir()

    resumed = _manager(tmp_path, ckpt).prepare("framework", repo)

    assert (resumed.integration_path / ".git").is_file()
    assert not (resumed.integration_path / "runtime-cache").exists()
    assert _git(resumed.integration_path, "branch", "--show-current") == resumed.work_branch


def test_terminal_cleanup_removes_worktree_and_empty_branch(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    workspace = manager.prepare("framework", repo)
    path = workspace.integration_path

    manager.cleanup_terminal()

    assert not path.exists()
    assert "quark-quant-perf-session" not in _git(repo, "branch", "--format=%(refname:short)")
    assert not manager.root_dir.exists()


@pytest.mark.parametrize(
    "relative_path",
    [
        "__pycache__/kernel.cpython-312.pyc",
        "aiter/jit/flydsl_cache/kernel_hash/gpu_hash.pkl",
        "aiter/jit/flydsl_cache/kernel_hash/gpu_hash.lock",
    ],
)
def test_terminal_cleanup_ignores_runtime_cache_artifacts(tmp_path, relative_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("framework", repo)
    cache = workspace.integration_path / relative_path
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"runtime compilation cache")

    manager.cleanup_terminal()

    assert ckpt.state["cleanup"]["status"] == "complete"
    assert not workspace.integration_path.exists()
    assert (
        workspace.work_branch
        not in _git(
            repo,
            "branch",
            "--format=%(refname:short)",
        ).splitlines()
    )


def test_prepare_recreates_branch_after_terminal_cleanup_for_resume(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("kernel", repo)

    manager.cleanup_terminal()
    assert "quark-quant-perf-session" not in _git(repo, "branch", "--format=%(refname:short)")

    resumed = _manager(tmp_path, ckpt).prepare("kernel", repo)

    assert resumed.integration_path.is_dir()
    assert _git(resumed.integration_path, "branch", "--show-current") == ("quark-quant-perf-session")
    assert _git(resumed.integration_path, "rev-parse", "HEAD") == (workspace.base_sha)
    assert ckpt.state["cleanup"]["status"] == "pending"


def test_terminal_cleanup_drops_branch_with_only_empty_commits(tmp_path):
    repo = _repo(tmp_path)
    manager = _manager(tmp_path)
    workspace = manager.prepare("framework", repo)
    _git(workspace.integration_path, "commit", "--allow-empty", "-m", "baseline")

    manager.cleanup_terminal()

    assert "quark-quant-perf-session" not in _git(repo, "branch", "--format=%(refname:short)")


def test_terminal_cleanup_keeps_branch_with_committed_changes(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("kernel", repo)
    (workspace.integration_path / "kernel.py").write_text("VALUE = 3\n")
    _git(workspace.integration_path, "add", "kernel.py")
    _git(workspace.integration_path, "commit", "-m", "keep optimization")
    final_sha = _git(workspace.integration_path, "rev-parse", "HEAD")

    manager.cleanup_terminal()

    assert not workspace.integration_path.exists()
    assert "quark-quant-perf-session" in _git(repo, "branch", "--format=%(refname:short)")
    assert ckpt.state["repo_workspaces"]["kernel"]["final_sha"] == final_sha
    assert ckpt.state["cleanup"]["status"] == "complete"


def test_terminal_cleanup_checkpoints_retained_branch_before_removal(
    tmp_path,
    monkeypatch,
):
    repo = _repo(tmp_path)
    session_dir = tmp_path / "session"
    ckpt = Checkpoint.fresh(
        Spec(
            model_dir="model",
            base_model="model",
            framework="vllm",
            gpu_type="mi300x",
            gpu_arch="MI300X",
            isl=128,
            osl=128,
            quant_strategy="fp8",
            session_dir=str(session_dir),
        )
    )
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("kernel", repo)
    (workspace.integration_path / "kernel.py").write_text("VALUE = 5\n")
    _git(workspace.integration_path, "add", "kernel.py")
    _git(workspace.integration_path, "commit", "-m", "keep optimization")
    final_sha = _git(workspace.integration_path, "rev-parse", "HEAD")
    remove_worktree: Callable[[Path, Path, str], None] = manager._remove_worktree

    def remove_then_interrupt(
        source_repo: Path,
        path: Path,
        resource_type: str,
    ) -> None:
        remove_worktree(source_repo, path, resource_type)
        raise KeyboardInterrupt

    monkeypatch.setattr(manager, "_remove_worktree", remove_then_interrupt)

    with pytest.raises(KeyboardInterrupt):
        manager.cleanup_terminal()

    persisted = Checkpoint.load(session_dir)
    assert persisted is not None
    record = persisted.state["repo_workspaces"]["kernel"]
    assert record["final_sha"] == final_sha
    assert record["branch_retained"] is True

    _manager(tmp_path, persisted).cleanup_terminal()

    assert workspace.work_branch in _git(repo, "branch", "--format=%(refname:short)").splitlines()


def test_terminal_cleanup_updates_both_roles_for_shared_repo(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    framework = manager.prepare("framework", repo)
    manager.prepare("kernel", repo)
    (framework.integration_path / "kernel.py").write_text("VALUE = 4\n")
    _git(framework.integration_path, "add", "kernel.py")
    _git(framework.integration_path, "commit", "-m", "keep optimization")

    manager.cleanup_terminal()

    for role in ("framework", "kernel"):
        record = ckpt.state["repo_workspaces"][role]
        assert record["status"] == "removed"
        assert record["branch_retained"] is True
        assert record["final_sha"]


def test_terminal_cleanup_refuses_unmarked_worktree(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("framework", repo)
    (workspace.integration_path.parent / ".quark-quant-perf-owned.json").unlink()

    manager.cleanup_terminal()

    assert workspace.integration_path.exists()
    assert ckpt.state["cleanup"]["status"] == "failed"
    assert "ownership marker missing" in ckpt.state["cleanup"]["errors"][0]


def test_terminal_cleanup_preserves_uncommitted_integration_changes(tmp_path):
    repo = _repo(tmp_path)
    ckpt = _ckpt()
    manager = _manager(tmp_path, ckpt)
    workspace = manager.prepare("framework", repo)
    (workspace.integration_path / "kernel.py").write_text("VALUE = 9\n")

    manager.cleanup_terminal()

    assert workspace.integration_path.exists()
    assert ckpt.state["cleanup"]["status"] == "failed"
    assert "dirty at terminal cleanup" in ckpt.state["cleanup"]["errors"][0]
