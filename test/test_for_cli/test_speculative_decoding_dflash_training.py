#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""DFlash-family training plumbing: checkpoints, retention, watchdog, sitecustomize, container launch.
Host-side tests need only stdlib and PyYAML; patch tests need ``QSD_TORCHSPEC_DIR`` and skip otherwise."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
import time
import types
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml

from quark.experimental.speculative_decoding.dflash_family import checkpoints, training, watchdog
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    CommandError,
    CommandResult,
    ForeignContainerError,
    RunIdentity,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON = REPO_ROOT / "examples" / "experimental" / "speculative_decoding" / "dflash_family" / "common"
SITECUSTOMIZE = COMMON / "python" / "sitecustomize.py"
DIGEST = "sha256:" + "ab" * 32


# --------------------------------------------------------------------------- fixtures


def _make_iter(
    root: Path,
    iteration: int,
    *,
    global_step: int | None = None,
    model_only: bool = False,
    omit: Sequence[str] = (),
    payload: bytes = b"w" * 128,
) -> Path:
    """A TorchSpec ``iter_*`` directory with the files ``checkpoint.save`` writes."""
    directory = root / checkpoints.iteration_dir_name(iteration)
    for sub in checkpoints.DCP_SUBDIRS:
        if model_only and sub == "optimizer":
            continue
        (directory / sub).mkdir(parents=True, exist_ok=True)
        if f"{sub}/.metadata" not in omit:
            (directory / sub / ".metadata").write_bytes(b"dcp-metadata-" + sub.encode())
        (directory / sub / "__0_0.distcp").write_bytes(payload + sub.encode())
    if "rng.pt" not in omit:
        (directory / "rng.pt").write_bytes(b"rng")
    if "meta.json" not in omit:
        step = iteration - 1 if global_step is None else global_step
        (directory / "meta.json").write_text(json.dumps({"iteration": iteration, "global_step": step}))
    return directory


def _track(root: Path, iteration: int) -> None:
    (root / checkpoints.TRACKER_FILE).write_text(str(iteration))


def _load_sitecustomize() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(f"qsd_site_under_test_{uuid.uuid4().hex}", SITECUSTOMIZE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def site() -> Iterator[types.ModuleType]:
    module = _load_sitecustomize()
    before = list(sys.meta_path)
    yield module
    sys.meta_path[:] = before


def _run_python(code: str, *, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    base = {key: value for key, value in os.environ.items() if not key.startswith("QSD_")}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env={**base, **env},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


# =========================================================================== checkpoints.py


def test_complete_checkpoint_has_all_five_pieces(tmp_path: Path) -> None:
    status = checkpoints.inspect_checkpoint(_make_iter(tmp_path, 101, global_step=100))
    assert status.complete and not status.model_only
    assert status.iteration == 101 and status.global_step == 100


@pytest.mark.parametrize(
    "piece", ["model/.metadata", "optimizer/.metadata", "lr_scheduler/.metadata", "rng.pt", "meta.json"]
)
def test_any_missing_piece_makes_a_checkpoint_incomplete(tmp_path: Path, piece: str) -> None:
    status = checkpoints.inspect_checkpoint(_make_iter(tmp_path, 7, omit=(piece,)))
    assert not status.complete
    assert any(item.startswith(piece) for item in status.missing), status.missing


def test_meta_json_must_carry_a_matching_global_step(tmp_path: Path) -> None:
    directory = _make_iter(tmp_path, 7)
    (directory / "meta.json").write_text(json.dumps({"iteration": 7}))
    assert "global_step" in " ".join(checkpoints.inspect_checkpoint(directory).missing)
    (directory / "meta.json").write_text("{not json")
    assert "unreadable" in " ".join(checkpoints.inspect_checkpoint(directory).missing)
    (directory / "meta.json").write_text(json.dumps({"iteration": 8, "global_step": 7}))
    assert "does not match" in " ".join(checkpoints.inspect_checkpoint(directory).missing)


def test_metadata_without_a_shard_is_incomplete(tmp_path: Path) -> None:
    directory = _make_iter(tmp_path, 3)
    (directory / "optimizer" / "__0_0.distcp").write_bytes(b"")
    assert "optimizer/*.distcp" in " ".join(checkpoints.inspect_checkpoint(directory).missing)


def test_model_only_snapshot_is_recognised(tmp_path: Path) -> None:
    status = checkpoints.inspect_checkpoint(_make_iter(tmp_path, 9, model_only=True))
    assert status.model_only and not status.complete


def test_require_resumable_follows_the_tracker_not_the_newest_directory(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    with pytest.raises(checkpoints.IncompleteCheckpointError, match="skipping load"):
        checkpoints.require_resumable(root)
    _make_iter(root, 5)
    _make_iter(root, 9, omit=("rng.pt",))
    _track(root, 9)
    with pytest.raises(checkpoints.IncompleteCheckpointError, match="rng.pt"):
        checkpoints.require_resumable(root)
    _track(root, 5)
    assert checkpoints.require_resumable(root).iteration == 5
    _track(root, 6)
    with pytest.raises(checkpoints.IncompleteCheckpointError, match="does not exist"):
        checkpoints.require_resumable(root)
    (root / checkpoints.TRACKER_FILE).write_text("x")
    with pytest.raises(ValueError, match="single iteration"):
        checkpoints.read_tracker(root)


def test_tree_hash_is_content_based_and_order_independent(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    for root, order in ((first, ("x", "y/z")), (second, ("y/z", "x"))):
        for name in order:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(name.encode())
    (second / "empty_dir").mkdir()
    os.utime(second / "x", (1, 1))
    assert checkpoints.tree_sha256(first) == checkpoints.tree_sha256(second)
    (second / "x").write_bytes(b"changed")
    assert checkpoints.tree_sha256(first) != checkpoints.tree_sha256(second)
    (second / "x").write_bytes(b"x")
    (second / "x").rename(second / "x2")
    assert checkpoints.tree_sha256(first) != checkpoints.tree_sha256(second)


@pytest.mark.skipif(shutil.which("sha256sum") is None or shutil.which("find") is None, reason="needs coreutils")
def test_tree_hash_matches_the_documented_shell_pipeline(tmp_path: Path) -> None:
    root = _make_iter(tmp_path, 12)
    pipeline = "find . -type f | sed 's|^\\./||' | LC_ALL=C sort | xargs sha256sum | sha256sum"
    shell = subprocess.run(["bash", "-c", pipeline], cwd=root, capture_output=True, text=True, check=True)
    assert shell.stdout.split()[0] == checkpoints.tree_sha256(root) == checkpoints.checkpoint_sha256(root)
    assert checkpoints.model_sha256(root) == checkpoints.tree_sha256(root / "model")


def test_tree_hash_refuses_symlinks_inside_but_follows_a_symlinked_root(tmp_path: Path) -> None:
    root = _make_iter(tmp_path / "ckpt", 4)
    link = tmp_path / "link"
    link.symlink_to(root, target_is_directory=True)
    assert checkpoints.tree_sha256(link) == checkpoints.tree_sha256(root)
    (root / "evil").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="symlink"):
        checkpoints.tree_sha256(root)


def test_load_root_target_names_the_tracked_iteration(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    iteration = _make_iter(root, 51, global_step=50)
    with pytest.raises(FileNotFoundError, match="not a TorchSpec load root"):
        checkpoints.load_root_target(root)
    _track(root, 51)
    assert checkpoints.load_root_target(root) == iteration.resolve()
    iteration.rename(root / "moved")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        checkpoints.load_root_target(root)


def _retention_tree(tmp_path: Path) -> tuple[Path, Path]:
    run_root = tmp_path / "run"
    root = run_root / "dflash2" / "lineages" / "L" / "stages" / "main" / "train" / "checkpoints"
    for iteration in (100, 200, 300, 400, 500, 600):
        _make_iter(root, iteration)
    _make_iter(root, 50, omit=("optimizer/.metadata",))  # interrupted old save
    _make_iter(root, 150, model_only=True)  # pruned earlier, no longer a candidate
    _make_iter(root, 250, model_only=True)  # pruned earlier, still a candidate
    _make_iter(root, 700, omit=("meta.json",))  # a save in progress
    (root / "iter_0000400_hf").mkdir()  # an export where it does not belong
    (root / "iter_0000999").symlink_to(root / "iter_0000100", target_is_directory=True)
    (root / "best_meta.json").write_text("{}")
    _track(root, 600)
    return run_root, root


def test_retention_plan_keeps_newest_candidates_and_protected(tmp_path: Path) -> None:
    run_root, root = _retention_tree(tmp_path)
    plan = checkpoints.plan_retention(
        root, run_root=run_root, candidates=(250, 300), stage_final=None, protect=(200,), keep_latest_complete=2
    )
    kinds = {action.iteration: action.kind for action in plan.actions}
    assert kinds == {
        50: "delete",
        100: "delete",
        150: "delete",
        200: "keep",
        250: "keep",
        300: "prune-optimizer",
        400: "delete",
        500: "keep",
        600: "keep",
        700: "keep",
    }
    assert any("iter_0000400_hf" in w and "exports belong outside" in w for w in plan.warnings)
    assert any("iter_0000999" in w for w in plan.warnings)
    assert plan.bytes_freed > 0


def test_retention_refuses_too_many_model_only_snapshots(tmp_path: Path) -> None:
    run_root, root = _retention_tree(tmp_path)
    with pytest.raises(ValueError, match="max_model_only"):
        checkpoints.plan_retention(root, run_root=run_root, candidates=(100, 200, 250, 300, 400), max_model_only=4)


def test_retention_never_acts_outside_the_run_root(tmp_path: Path) -> None:
    _, root = _retention_tree(tmp_path)
    with pytest.raises(checkpoints.RetentionScopeError):
        checkpoints.plan_retention(root, run_root=tmp_path / "elsewhere")
    with pytest.raises(checkpoints.RetentionScopeError):
        checkpoints.plan_retention(root, run_root=root)  # the root itself is not "inside"


def test_retention_without_a_complete_checkpoint_deletes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "run" / "s" / "checkpoints"
    _make_iter(root, 1, omit=("rng.pt",))
    plan = checkpoints.plan_retention(root, run_root=tmp_path / "run")
    assert not plan.changes and "no complete checkpoint" in " ".join(plan.warnings)


def test_apply_retention_dry_run_then_real(tmp_path: Path) -> None:
    run_root, root = _retention_tree(tmp_path)
    plan = checkpoints.plan_retention(root, run_root=run_root, candidates=(250, 300), protect=(200,))
    audit = tmp_path / "retention.jsonl"
    done = checkpoints.apply_retention(plan, dry_run=True, audit_log=audit)
    assert done and all((root / checkpoints.iteration_dir_name(a.iteration)).exists() for a in done)
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    assert len(records) == len(done) and all(r["dry_run"] for r in records)

    removed: list[Path] = []

    def remover(path: Path) -> None:
        removed.append(path)
        shutil.rmtree(path)

    checkpoints.apply_retention(plan, audit_log=audit, remover=remover)
    assert not (root / "iter_0000100").exists() and not (root / "iter_0000050").exists()
    assert not (root / "iter_0000300" / "optimizer").exists() and (root / "iter_0000300" / "model").is_dir()
    assert checkpoints.inspect_checkpoint(root / "iter_0000300").model_only
    assert (root / "iter_0000200").is_dir() and (root / "iter_0000600").is_dir() and (root / "iter_0000700").is_dir()
    assert (root / "iter_0000400_hf").is_dir() and (root / "best_meta.json").is_file()
    assert {p.name for p in removed} == {"iter_0000050", "iter_0000100", "iter_0000150", "iter_0000400", "optimizer"}
    assert len(audit.read_text().splitlines()) == 2 * len(done)


def test_apply_retention_refuses_a_target_that_became_the_resume_point(tmp_path: Path) -> None:
    run_root, root = _retention_tree(tmp_path)
    plan = checkpoints.plan_retention(root, run_root=run_root, candidates=(250, 300), protect=(200,))
    _track(root, 50)
    with pytest.raises(checkpoints.RetentionScopeError, match="resume target"):
        checkpoints.apply_retention(plan)


def test_default_candidates_include_the_stage_final(tmp_path: Path) -> None:
    root = tmp_path / "c"
    statuses = [checkpoints.inspect_checkpoint(_make_iter(root, i)) for i in range(100, 1100, 100)]
    picked = checkpoints.default_candidates(statuses, stage_final=1000, max_model_only=4)
    assert 1000 in picked and len(picked) == 4 and len(set(picked)) == 4


# =========================================================================== watchdog.py


def _train(step: int, t: float, **extra: Any) -> dict[str, Any]:
    record = {
        "_timestamp": t,
        "train/step": step,
        "train/global_step": step,
        "train/avg_loss": 2.0,
        "train/grad_norm": 1.0,
        "train/lr": 1e-4,
        "qsd/adam_step": float(step),
    }
    record.update(extra)
    return record


@pytest.mark.parametrize(
    "extra",
    [
        {"train/avg_loss": float("nan")},
        {"train/grad_norm": float("inf")},
        {"train/l1_loss": float("-inf")},
        {"train/ploss_3": "NaN"},
    ],
)
def test_nonfinite_loss_or_grad_norm_trips_immediately(extra: dict[str, Any]) -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    assert state.observe_metric(_train(1, 10.0), 10.0) is None
    alert = state.observe_metric(_train(2, 20.0, **extra), 20.0)
    assert alert is not None and alert.rule == "nonfinite-metric"


def test_nonfinite_eval_loss_trips_but_other_keys_do_not() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    assert state.observe_metric({"perf/step_time": float("nan"), "train/step": 1}, 1.0) is None
    alert = state.observe_metric({"eval/avg_loss": float("nan"), "eval/step": 5}, 2.0)
    assert alert is not None and alert.rule == "nonfinite-metric"


def test_silent_skips_are_detected_from_the_adam_counter() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(max_consecutive_skipped=3), start_time=0.0)
    assert state.observe_metric(_train(1, 1.0, **{"qsd/adam_step": 1.0}), 1.0) is None
    for step in (2, 3):  # global_step advances, AdamW does not
        assert state.observe_metric(_train(step, float(step), **{"qsd/adam_step": 1.0}), 1.0) is None
    assert state.skip_streak == 2
    assert state.observe_metric(_train(4, 4.0, **{"qsd/adam_step": 2.0}), 4.0) is None
    assert state.skip_streak == 0
    for step in (5, 6):
        assert state.observe_metric(_train(step, float(step), **{"qsd/adam_step": 2.0}), 1.0) is None
    alert = state.observe_metric(_train(7, 7.0, **{"qsd/adam_step": 2.0}), 7.0)
    assert alert is not None and alert.rule == "skipped-steps" and alert.evidence["streak"] == 3


def test_a_relaunch_replay_does_not_count_as_skips() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(max_consecutive_skipped=2), start_time=0.0)
    for step in (10, 11, 12):
        state.observe_metric(_train(step, float(step)), float(step))
    # resumed from the checkpoint at step 10: steps replay with a restored AdamW counter
    assert state.observe_metric(_train(11, 20.0, **{"qsd/adam_step": 11.0}), 20.0) is None
    assert state.observe_metric(_train(12, 21.0, **{"qsd/adam_step": 12.0}), 21.0) is None
    assert state.skip_streak == 0 and state.skipped_total == 0


def test_zero_grad_norm_counts_as_skip_only_without_the_adam_counter() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(max_consecutive_skipped=2), start_time=0.0)
    base = {"qsd/adam_step": float("nan"), "train/grad_norm": 0.0}
    state.observe_metric(_train(1, 1.0, **base), 1.0)
    alert = state.observe_metric(_train(2, 2.0, **base), 2.0)
    assert alert is not None and alert.rule == "skipped-steps"


def _feed(state: watchdog.WatchdogState, seconds: float, steps_per_s: float, start: float = 0.0) -> float:
    t, step = start, int(state.last_step or 0)
    while t < start + seconds:
        t += 10.0
        step += max(1, round(steps_per_s * 10.0)) if steps_per_s > 0 else 0
        if steps_per_s > 0:
            state.observe_metric(_train(step, t), t)
        alert = state.check_time(t)
        if alert is not None:
            return -t
    return t


def test_throughput_below_half_of_baseline_for_30_minutes_trips() -> None:
    config = watchdog.WatchdogConfig(baseline_samples_per_s=16.0, global_batch_size=16, stall_timeout_s=None)
    state = watchdog.WatchdogState(config, start_time=0.0)
    end = _feed(state, 3600.0, steps_per_s=0.4)  # 6.4 samples/s < 8.0
    assert end < 0 and state.alert is not None and state.alert.rule == "throughput"
    assert -end >= 1800.0 and -end <= 1800.0 + 30.0


def test_a_short_dip_does_not_trip_but_a_healthy_run_never_does() -> None:
    config = watchdog.WatchdogConfig(baseline_samples_per_s=16.0, global_batch_size=16, stall_timeout_s=None)
    state = watchdog.WatchdogState(config, start_time=0.0)
    t = _feed(state, 1200.0, steps_per_s=1.0)
    t = _feed(state, 1200.0, steps_per_s=0.2, start=t)  # 20 min at 3.2 samples/s
    t = _feed(state, 3600.0, steps_per_s=1.0, start=t)
    assert t > 0 and state.alert is None


def test_stall_and_startup_timeouts() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(startup_timeout_s=600.0), start_time=0.0)
    assert state.check_time(599.0) is None
    assert (alert := state.check_time(600.0)) is not None and alert.rule == "startup-timeout"
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(stall_timeout_s=1800.0), start_time=0.0)
    state.observe_metric(_train(1, 100.0), 100.0)
    assert state.check_time(1899.0) is None
    assert (alert := state.check_time(1900.0)) is not None and alert.rule == "stall"


@pytest.mark.parametrize(
    ("line", "rule"),
    [
        ("(TrainerActor pid=7) INFO Model checkpoint /x not found; skipping load.", "log-pattern"),
        ("ERROR Failed to load model from /x: boom", "log-pattern"),
        ("INFO Synced optimizer fp32 master params from bf16 model weights (lossy)", "log-pattern"),
        ("ERROR Engine dispatch failed: timeout", "log-pattern"),
        ("WARNING Pool insufficient for dispatch (pool_size=0, need=16)", "log-pattern"),
        ("ray.exceptions.ActorDiedError: The actor died unexpectedly before finishing this task.", "ray-actor-death"),
        ("CRITICAL Engine actor died, terminating inference manager", "ray-actor-death"),
        ("Memory access fault by GPU node-6 (Agent handle: 0x1) on address 0x2.", "gpu-fault"),
        ("RuntimeError: [qsd] adamw-restore FAILED: /x holds AdamW moments", "qsd-patch"),
        ("[qsd] pinned-h2d FAILED: ['hidden_states'] reached _to_device unpinned", "qsd-patch"),
    ],
)
def test_log_lines_that_trip(line: str, rule: str) -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    alert = state.observe_log_line(line, 1.0)
    assert alert is not None and alert.rule == rule


def test_benign_log_lines_and_normal_output_do_not_trip() -> None:
    config = watchdog.WatchdogConfig(benign_patterns=("Failed to load image Python extension",))
    state = watchdog.WatchdogState(config, start_time=0.0)
    for line in (
        "UserWarning: Failed to load image Python extension: libjpeg",
        "INFO LR scheduler checkpoint not found at /x, skipping LR scheduler load.",
        "INFO TRAIN_STEP step=5 loss=1.234",
        "[qsd] adamw-restore ok n_states=3 step=4 rank=0",
    ):
        assert state.observe_log_line(line, 1.0) is None


def test_ray_teardown_after_completion_is_not_an_actor_death() -> None:
    death = "(TrainerActor pid=5) WARNING __iter__: Exception waiting for data: The actor died unexpectedly before"
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    assert (alert := state.observe_log_line(death, 1.0)) is not None and alert.rule == "ray-actor-death"
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    assert state.observe_log_line("INFO Training completed: 30 steps in 250.2s | avg inference=1.1", 1.0) is None
    assert state.observe_log_line(death, 2.0) is None
    assert (alert := state.observe_log_line("ERROR Failed to load x", 3.0)) is not None  # still fatal afterwards
    lines = _log_lines("fresh")
    problems, _ = training.scan_training_log([*lines, death], kind="fresh", world_size=2, expect_completed=True)
    assert problems == []
    problems, _ = training.scan_training_log([death, *lines], kind="fresh", world_size=2, expect_completed=True)
    assert any("The actor died" in p for p in problems)


def test_docker_gpu_probe_reports_foreign_load(monkeypatch: pytest.MonkeyPatch) -> None:
    reports = iter(
        [types.SimpleNamespace(ok=True), types.SimpleNamespace(ok=False, summary=lambda: "pid 7 holds 3 GB")]
    )
    seen: list[Any] = []

    def fake_check(identity: RunIdentity, *, gpus: Any = None, runner: Any = None) -> Any:
        seen.append((identity.run_id, gpus))
        return next(reports)

    monkeypatch.setattr(watchdog, "check_external_gpu_load", fake_check)
    probe = watchdog.docker_gpu_probe(IDENTITY, [4, 5])
    assert probe() == [] and probe() == ["pid 7 holds 3 GB"] and seen == [("dflash2-quick-1", [4, 5])] * 2


def test_disk_gpu_and_container_rules() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(external_gpu_polls=2), start_time=0.0)
    assert state.observe_disk(300 * 10**9, 1.0) is None
    assert (alert := state.observe_disk(150 * 10**9, 1.0, path="/run")) is not None and alert.rule == "disk"
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(external_gpu_polls=2), start_time=0.0)
    assert state.observe_gpu(["pid 9 holds 3 GB"], 1.0) is None
    assert state.observe_gpu([], 2.0) is None
    assert state.observe_gpu(["pid 9 holds 3 GB"], 3.0) is None
    assert (alert := state.observe_gpu(["pid 9 holds 3 GB"], 4.0)) is not None and alert.rule == "external-gpu-load"
    assert state.observe_container(True, None, 5.0) is None
    assert state.observe_container(False, 0, 5.0) is None
    assert (alert := state.observe_container(False, 137, 5.0)) is not None and alert.rule == "container-exit"


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        watchdog.WatchdogConfig(max_consecutive_skipped=0)
    with pytest.raises(ValueError):
        watchdog.WatchdogConfig(throughput_fraction=0.0)
    with pytest.raises(ValueError):
        watchdog.WatchdogConfig(baseline_samples_per_s=-1.0)


def test_file_tail_reads_complete_lines_only(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    tail = watchdog.FileTail(path)
    assert tail.read_lines() == []
    path.write_text("one\ntw")
    assert tail.read_lines() == ["one"]
    with path.open("a") as handle:
        handle.write("o\r\nthree\n")
    assert tail.read_lines() == ["two", "three"]
    path.write_text("new\n")
    assert tail.read_lines() == ["new"]
    assert watchdog.FileTail(path, from_end=True).read_lines() == []


def test_metrics_round_trip_with_nan(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"train/avg_loss": NaN, "train/step": 1}\n\nnot json\n{"train/grad_norm": Infinity}\n')
    records = watchdog.read_metrics(path)
    assert len(records) == 2 and math.isnan(records[0]["train/avg_loss"]) and math.isinf(records[1]["train/grad_norm"])


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_watchdog_loop_stops_training_and_writes_the_alert(tmp_path: Path) -> None:
    stage = tmp_path / "run" / "dflash2" / "lineages" / "L" / "stages" / "main"
    ckpts = stage / "train" / "checkpoints"
    _make_iter(ckpts, 11, global_step=10)
    _track(ckpts, 11)
    metrics = stage / "metrics.jsonl"
    metrics.write_text(json.dumps(_train(1, 0.0, **{"train/avg_loss": float("nan")})) + "\n")  # an older attempt
    clock = _Clock()
    stops: list[str] = []
    polls = {"n": 0}

    def container() -> tuple[bool, int | None]:
        polls["n"] += 1
        with metrics.open("a") as handle:
            loss = float("nan") if polls["n"] == 3 else 1.5
            handle.write(json.dumps(_train(polls["n"], clock.now, **{"train/avg_loss": loss})) + "\n")
        return True, None

    loop = watchdog.WatchdogLoop(
        watchdog.WatchdogConfig(),
        metrics_path=metrics,
        alert_path=tmp_path / "run" / "dflash2" / "ALERT.json",
        container_probe=container,
        stop_action=lambda alert: stops.append(alert.rule) or "stopped qsd-x",
        disk_path=tmp_path,
        disk_free=lambda path: 10**15,
        checkpoints_root=ckpts,
        context={"method": "dflash2"},
        clock=clock,
        sleep=clock.sleep,
        poll_interval_s=30.0,
    )
    outcome = loop.run()
    assert outcome.status == "alert" and outcome.exit_code == 2 and stops == ["nonfinite-metric"]
    assert polls["n"] == 3  # the NaN of the older attempt was not judged
    alert = watchdog.read_alert(tmp_path / "run" / "dflash2" / "ALERT.json")
    assert alert is not None and alert["rule"] == "nonfinite-metric" and alert["action"] == "stopped qsd-x"
    assert alert["last_complete_checkpoint"]["iteration"] == 11 and alert["context"] == {"method": "dflash2"}
    assert len((tmp_path / "run" / "dflash2" / "alerts.jsonl").read_text().splitlines()) == 1


def test_watchdog_loop_finishes_when_the_container_exits_cleanly(tmp_path: Path) -> None:
    clock = _Clock()
    log = tmp_path / "train-01.log"
    log.write_text("INFO TRAIN_STEP step=1 loss=1.0\n")
    states = iter([(True, None), (False, 0)])
    loop = watchdog.WatchdogLoop(
        watchdog.WatchdogConfig(),
        metrics_path=tmp_path / "metrics.jsonl",
        alert_path=tmp_path / "ALERT.json",
        log_path=log,
        container_probe=lambda: next(states),
        clock=clock,
        sleep=clock.sleep,
    )
    outcome = loop.run()
    assert outcome.status == "finished" and outcome.exit_code == 0 and outcome.container_exit_code == 0
    assert not (tmp_path / "ALERT.json").exists()


def test_watchdog_loop_rides_out_a_busy_docker_daemon_but_not_a_dead_one(tmp_path: Path) -> None:
    """A failed ``docker inspect`` reads as running for a bounded number of polls, then propagates."""
    clock = _Clock()
    states = iter([(True, None), "fail", "fail", (True, None), "fail", (False, 0)])

    def probe() -> tuple[bool, int | None]:
        state = next(states)
        if state == "fail":
            raise CommandError(CommandResult(("docker", "inspect"), 1, "", "daemon busy"))
        assert isinstance(state, tuple)
        return state

    def loop(container_probe: Callable[[], tuple[bool, int | None]]) -> watchdog.WatchdogLoop:
        return watchdog.WatchdogLoop(
            watchdog.WatchdogConfig(),
            metrics_path=tmp_path / "metrics.jsonl",
            alert_path=tmp_path / "ALERT.json",
            container_probe=container_probe,
            clock=clock,
            sleep=clock.sleep,
        )

    outcome = loop(probe).run()
    assert outcome.status == "finished" and outcome.container_exit_code == 0
    assert not (tmp_path / "ALERT.json").exists()

    calls = {"n": 0}

    def dead() -> tuple[bool, int | None]:
        calls["n"] += 1
        raise CommandError(CommandResult(("docker", "inspect"), 1, "", "daemon gone"))

    with pytest.raises(CommandError, match="daemon gone"):
        loop(dead).run()
    assert calls["n"] == watchdog.CONTAINER_PROBE_MAX_FAILURES


def test_watchdog_loop_trips_on_a_log_line_and_a_crashed_container(tmp_path: Path) -> None:
    clock = _Clock()
    log = tmp_path / "train-01.log"
    log.write_text("ok\n(TrainerActor pid=3) ERROR Failed to load model from /x\n")
    loop = watchdog.WatchdogLoop(
        watchdog.WatchdogConfig(),
        metrics_path=tmp_path / "metrics.jsonl",
        alert_path=tmp_path / "ALERT.json",
        log_path=log,
        container_probe=lambda: (False, 1),
        stop_action=lambda alert: (_ for _ in ()).throw(RuntimeError("docker down")),
        clock=clock,
        sleep=clock.sleep,
    )
    outcome = loop.run()
    assert outcome.alert is not None and outcome.alert.rule == "log-pattern"
    assert "FAILED: docker down" in outcome.action


def test_watchdog_cli_watches_until_the_container_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stage = tmp_path / "run" / "dflash2" / "lineages" / "L" / "stages" / "main"
    (stage / "logs").mkdir(parents=True)
    (stage / "logs" / "train-02.log").write_text("hello\n")
    monkeypatch.setattr(watchdog, "docker_container_probe", lambda name, runner=None: lambda: (False, 0))
    code = watchdog.main(
        [
            "--stage-dir",
            str(stage),
            "--run-root",
            str(tmp_path / "run"),
            "--method",
            "dflash2",
            "--run-id",
            "r1",
            "--user",
            "u",
            "--min-free-gb",
            "0",
        ]  # fmt: skip
    )
    assert code == 0


# =========================================================================== sitecustomize.py (host side)


def test_source_hash_covers_decorators_and_methods(site: types.ModuleType, tmp_path: Path) -> None:
    source = tmp_path / "mod.py"
    source.write_text(
        "import functools\n\nclass A:\n    @staticmethod\n    def f():\n        return 1\n\n\ndef g(x):\n    return x\n"
    )
    method = site.source_sha256(str(source), "A.f")
    assert method == hashlib.sha256(b"@staticmethod\ndef f():\n    return 1").hexdigest()
    assert site.source_sha256(str(source), "g") == hashlib.sha256(b"def g(x):\n    return x").hexdigest()
    with pytest.raises(LookupError):
        site.source_sha256(str(source), "A.missing")


def test_verify_sources_raises_on_drift(site: types.ModuleType, tmp_path: Path) -> None:
    source = tmp_path / "pinned_mod.py"
    source.write_text("def load(actor):\n    return None\n")
    spec = importlib.util.spec_from_file_location("pinned_mod", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    good = site.source_sha256(str(source), "load")
    site.verify_sources(module, {"load": good})
    with pytest.raises(RuntimeError, match="source drift"):
        site.verify_sources(module, {"load": "0" * 64})
    with pytest.raises(RuntimeError, match="missing"):
        site.verify_sources(module, {"finalize_load": good})


def test_pinned_hashes_match_the_torchspec_checkout(site: types.ModuleType) -> None:
    checkout = os.environ.get("QSD_TORCHSPEC_DIR")
    if not checkout or not (Path(checkout) / "torchspec").is_dir():
        pytest.skip("set QSD_TORCHSPEC_DIR to a TorchSpec 076a738 checkout")
    files = {
        "torchspec.training.checkpoint": "torchspec/training/checkpoint.py",
        "torchspec.training.optimizer": "torchspec/training/optimizer.py",
        "torchspec.training.dflash_trainer": "torchspec/training/dflash_trainer.py",
        "torchspec.training.dflash2_trainer": "torchspec/training/dflash2_trainer.py",
        "torchspec.models.dflash": "torchspec/models/dflash.py",
        "torchspec.models.dflash2": "torchspec/models/dflash2.py",
        "torchspec.models.ops.flex_attention": "torchspec/models/ops/flex_attention.py",
        "torchspec.training.data_fetcher": "torchspec/training/data_fetcher.py",
    }
    # Every pinned TorchSpec definition is checked here (Ray's is pinned to Ray 2.59, checked in the image).
    assert {module for module in site.EXPECTED_SOURCE_SHA256 if module.startswith("torchspec.")} == set(files)
    for module, relative in files.items():
        for qualname, expected in site.EXPECTED_SOURCE_SHA256[module].items():
            assert site.source_sha256(str(Path(checkout) / relative), qualname) == expected, (module, qualname)


def test_moment_indices_parse_dcp_keys(site: types.ModuleType) -> None:
    keys = [
        "optim_state.optim.param_groups.0.lr",
        "optim_state.fp32_params.fc1.weight",
        *[f"optim_state.optim.state.{i}.{k}" for i in (0, 2) for k in ("exp_avg", "exp_avg_sq", "step")],
    ]
    assert site.moment_indices(keys) == (0, 2)
    assert site.moment_indices(["optim_state.optim.param_groups.0.lr"]) == ()
    with pytest.raises(RuntimeError, match="partial AdamW state"):
        site.moment_indices(["optim_state.optim.state.1.exp_avg"])


def test_post_import_hook_runs_after_the_module_executes(site: types.ModuleType, tmp_path: Path) -> None:
    package = f"qsdfake_{uuid.uuid4().hex[:8]}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    (tmp_path / package / "target.py").write_text("VALUE = 41\n")
    seen: list[int] = []

    def hook(module: types.ModuleType) -> None:
        seen.append(module.VALUE)
        module.VALUE = 42

    sys.path.insert(0, str(tmp_path))
    try:
        site.register_post_import_hook(f"{package}.target", hook)
        module = importlib.import_module(f"{package}.target")
        assert seen == [41] and module.VALUE == 42
        site.register_post_import_hook(f"{package}.target", hook)  # already imported: runs at once
        assert seen == [41, 42]
    finally:
        sys.path.remove(str(tmp_path))
        for name in [n for n in sys.modules if n.startswith(package)]:
            del sys.modules[name]


def test_tee_record_keeps_nan_and_flags_skipped_steps(site: types.ModuleType, tmp_path: Path) -> None:
    class Scalar:
        def item(self) -> float:
            return 2.5

    record = site.tee_record(
        {"train/grad_norm": float("inf"), "train/x": Scalar(), "nested": {"a": [1, Scalar()]}, "obj": object()},
        7,
        now=12.5,
    )
    assert record["_timestamp"] == 12.5 and record["_step"] == 7 and record["qsd/optimizer_skipped"] == 1.0
    assert record["train/x"] == 2.5 and record["nested"] == {"a": [1, 2.5]} and record["obj"] == "<object>"
    path = tmp_path / "m.jsonl"
    site.tee_metrics(str(path), {"train/grad_norm": 1.0, "train/avg_loss": float("nan")}, None)
    parsed = json.loads(path.read_text())
    assert parsed["qsd/optimizer_skipped"] == 0.0 and math.isnan(parsed["train/avg_loss"])
    site.tee_metrics(str(tmp_path / "missing" / "dir" / "m.jsonl"), {"a": 1}, None)  # never raises
    assert site._TEE_FAILURES == 1


def test_ray_visible_devices_fall_back_to_cuda_visible_devices(
    site: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    assert site.visible_ids_from_cuda_env(None) == ["4", "5", "6", "7"]
    assert site.visible_ids_from_cuda_env(["1"]) == ["1"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert site.visible_ids_from_cuda_env(None) == []
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert site.visible_ids_from_cuda_env(None) is None


def test_pin_batch_pins_only_pageable_cpu_tensors(site: types.ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")

    class Tensor(torch.Tensor):
        pass

    pinned: list[str] = []

    def fake_pin(self: torch.Tensor) -> torch.Tensor:
        pinned.append(str(self.dtype))
        return self.clone()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: self.dtype == torch.int32)
    batch = {"hidden_states": torch.ones(2, 3), "mask": torch.ones(2, dtype=torch.int32), "meta": [1, 2]}
    out = site.pin_batch(batch)
    assert pinned == ["torch.float32"]  # the already-pinned int32 tensor and the list are left alone
    assert (
        out["mask"] is batch["mask"]
        and out["meta"] is batch["meta"]
        and torch.equal(out["hidden_states"], batch["hidden_states"])
    )
    assert site.pin_batch(["not", "a", "dict"]) == ["not", "a", "dict"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert site.pin_batch(batch) is batch  # nothing to pin for without a GPU

    class Fetcher:
        marker = "inner"

        def __iter__(self):
            yield {"x": 1}
            yield {"x": 2}

    wrapped = site.PinnedBatches(Fetcher())
    assert wrapped.marker == "inner" and list(wrapped) == [{"x": 1}, {"x": 2}]


def test_neutralize_nonfinite_zeroes_only_the_bad_samples(site: types.ModuleType) -> None:
    torch = pytest.importorskip("torch")
    hidden = torch.ones(3, 4, 2)
    hidden[1, 3, 0] = float("nan")
    last = torch.ones(3, 4, 2)
    last[2, 0, 1] = float("inf")
    mask = torch.ones(3, 4, dtype=torch.long)
    batch = {"hidden_states": hidden, "last_hidden_states": last, "loss_mask": mask, "input_ids": torch.zeros(3, 4)}
    out, count = site.neutralize_nonfinite(batch)
    assert int(count) == 2
    assert out["loss_mask"].tolist() == [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert torch.isfinite(out["hidden_states"]).all() and torch.isfinite(out["last_hidden_states"]).all()
    assert out["hidden_states"][1, 3, 0] == 0 and out["hidden_states"][0].eq(1).all()  # good samples are untouched
    assert out["input_ids"] is batch["input_ids"] and out["hidden_states"] is hidden  # cleaned in place, no copy
    clean = {"hidden_states": torch.ones(2, 3, 2), "loss_mask": torch.ones(2, 3)}
    out, count = site.neutralize_nonfinite(clean)
    assert int(count) == 0 and torch.equal(out["hidden_states"], clean["hidden_states"])
    assert torch.equal(out["loss_mask"], clean["loss_mask"])
    assert site.neutralize_nonfinite({"hidden_states": hidden}) == ({"hidden_states": hidden}, None)  # no loss mask
    assert site.neutralize_nonfinite(["not", "a", "dict"]) == (["not", "a", "dict"], None)


def test_nonfinite_guard_wraps_the_train_step_and_eval_forward_of_real_torchspec(tmp_path: Path) -> None:
    checkout = os.environ.get("QSD_TORCHSPEC_DIR")
    if not checkout or not (Path(checkout) / "torchspec").is_dir():
        pytest.skip("set QSD_TORCHSPEC_DIR to a TorchSpec 076a738 checkout")
    pytest.importorskip("torch")
    pytest.importorskip("ray")
    result = _run_python(
        """
        import json, sys, types, torch
        # dflash_trainer imports the full training stack; Mooncake ships only in the training image.
        sys.modules.setdefault("mooncake", types.ModuleType("mooncake"))
        sys.modules.setdefault("mooncake.store", types.SimpleNamespace(MooncakeDistributedStore=object))
        try:
            from torchspec.training.dflash_trainer import DFlashTrainer
        except ImportError as error:
            print(json.dumps({"skip": repr(error)}))
            sys.exit(0)
        import sitecustomize

        class Event:  # _train_step times its phases with CUDA events; this host may have none
            def __init__(self, **kwargs):
                pass

            def record(self):
                pass

        torch.cuda.Event = Event
        seen = []
        trainer = object.__new__(DFlashTrainer)
        trainer._forward = lambda batch: seen.append(batch["loss_mask"].tolist()) or (None,) * 7

        bad = torch.ones(1, 3, 2)
        bad[0, 2, 1] = float("nan")
        good = {"hidden_states": torch.ones(1, 3, 2), "loss_mask": torch.ones(1, 3)}
        try:
            DFlashTrainer._train_step(trainer, batch={"hidden_states": bad, "loss_mask": torch.ones(1, 3)},
                                      accumulation_steps=1, step=1, batch_idx=0, num_batches=1)
        except Exception:
            pass  # the stand-in forward returns no tensors; only the guarded input matters here
        try:
            DFlashTrainer.eval_forward(trainer, good)
        except Exception:
            pass
        print(json.dumps({"patched": [getattr(DFlashTrainer._train_step, "__qsd_patched__", False),
                                      getattr(DFlashTrainer.eval_forward, "__qsd_patched__", False)],
                          "seen": seen, "finite": bool(torch.isfinite(bad).all())}))
        """,
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), checkout]),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_NONFINITE_GUARD": "1",
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    if "skip" in payload:
        pytest.skip(f"torchspec.training.dflash_trainer is not importable here: {payload['skip']}")
    assert payload["patched"] == [True, True]
    assert payload["seen"] == [[[0.0, 0.0, 0.0]], [[1.0, 1.0, 1.0]]] and payload["finite"] is True
    assert "[qsd] nonfinite-guard armed" in result.stderr
    assert "[qsd] nonfinite-guard neutralized 1 sample(s)" in result.stderr


def test_unpinned_tensors_names_the_cpu_tensors_that_are_not_pinned(
    site: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: self.dtype == torch.int32)
    batch = {"a": torch.ones(2, 3), "pinned": torch.ones(2, dtype=torch.int32), "empty": torch.ones(0), "meta": [1]}
    assert site.unpinned_tensors(batch) == ["a"]  # pinned, empty and non-tensor values are fine
    assert site.unpinned_tensors(["not", "a", "dict"]) == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert site.unpinned_tensors(batch) == []  # nothing to pin without a GPU


def test_arrival_check_reports_an_unpinned_batch_once(
    site: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: self.dtype == torch.int32)
    owner = types.SimpleNamespace()
    site.check_arrival(owner, {"x": torch.ones(2, dtype=torch.int32)})
    assert "pinned-h2d" not in capsys.readouterr().err
    for _ in range(3):
        site.check_arrival(owner, {"hidden_states": torch.ones(2, 3)})
    lines = [line for line in capsys.readouterr().err.splitlines() if "pinned-h2d FAILED" in line]
    assert len(lines) == 1 and "['hidden_states']" in lines[0]


def test_pinned_batches_release_the_host_cache_and_log_the_pool(
    site: types.ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = pytest.importorskip("torch")
    releases: list[int] = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: releases.append(1), raising=False)
    monkeypatch.setattr(site, "pin_batch", lambda batch: batch)
    count = site.PINNED_LOG_EVERY * 2
    assert list(site.PinnedBatches(iter(range(count)))) == list(range(count))
    assert len(releases) == count // site.PINNED_RELEASE_EVERY
    pool = [line for line in capsys.readouterr().err.splitlines() if "pinned-h2d pool" in line]
    assert [f"batches={site.PINNED_LOG_EVERY * n}" in line for n, line in enumerate(pool, 1)] == [True, True]


@pytest.mark.skipif(
    not os.environ.get("QSD_TORCHSPEC_DIR") or not __import__("importlib").util.find_spec("torch"),
    reason="needs a TorchSpec 076a738 checkout and torch",
)
def test_prefetched_batches_arrive_pinned_in_to_device_on_a_gpu(tmp_path: Path) -> None:
    result = _run_python(
        """
        import json, torch
        if not torch.cuda.is_available():
            print(json.dumps({"skip": True})); raise SystemExit(0)
        import sitecustomize
        from torchspec.training.data_fetcher import PrefetchedDataFetcher

        class Inner:
            def __iter__(self):
                for n in (3, 5, 1000):
                    yield {"hidden_states": torch.ones(1, n, 8), "input_ids": torch.arange(n)}

        seen = []
        original = PrefetchedDataFetcher._to_device
        def spy(self, batch):
            seen.append([v.is_pinned() for v in batch.values()])
            return original(self, batch)
        PrefetchedDataFetcher._to_device = spy
        fetcher = PrefetchedDataFetcher(Inner(), prefetch_depth=2, target_device=torch.device("cuda:0"))
        out = [batch["input_ids"].device.type for batch in fetcher]
        print(json.dumps({"seen": seen, "out": out}))
        """,
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), os.environ["QSD_TORCHSPEC_DIR"]]),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_PINNED_H2D": "1",
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    if payload.get("skip"):
        pytest.skip("no GPU in this environment")
    assert payload["seen"] == [[True, True]] * 3 and payload["out"] == ["cuda"] * 3
    assert "pinned-h2d FAILED" not in result.stderr


def test_pinned_h2d_patch_wraps_the_prefetch_loop_of_real_torchspec(tmp_path: Path) -> None:
    checkout = os.environ.get("QSD_TORCHSPEC_DIR")
    if not checkout or not (Path(checkout) / "torchspec").is_dir():
        pytest.skip("set QSD_TORCHSPEC_DIR to a TorchSpec 076a738 checkout")
    pytest.importorskip("torch")
    pytest.importorskip("ray")
    result = _run_python(
        """
        import json, torch
        import sitecustomize
        from torchspec.training.data_fetcher import PrefetchedDataFetcher

        class Inner:
            def __iter__(self):
                yield {"input_ids": torch.arange(4)}
                yield {"input_ids": torch.arange(4) + 4}

        class Failing:
            def __iter__(self):
                yield {"input_ids": torch.arange(2)}
                raise RuntimeError("fetch failed")

        fetcher = PrefetchedDataFetcher(Inner(), prefetch_depth=2, target_device=torch.device("cpu"))
        got = [batch["input_ids"].tolist() for batch in fetcher]
        failing = PrefetchedDataFetcher(Failing(), prefetch_depth=2, target_device=torch.device("cpu"))
        first = next(iter(failing))["input_ids"].tolist()
        try:
            next(failing)
            error = None
        except RuntimeError as exc:
            error = str(exc)
        print(json.dumps({"patched": getattr(PrefetchedDataFetcher._prefetch_loop, "__qsd_patched__", False),
                          "wrapped": type(fetcher.inner).__name__, "got": got, "first": first, "error": error}))
        """,
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), checkout]),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_PINNED_H2D": "1",
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["patched"] is True and payload["wrapped"] == "PinnedBatches"
    assert payload["got"] == [[0, 1, 2, 3], [4, 5, 6, 7]] and payload["first"] == [0, 1]
    assert payload["error"] == "fetch failed"
    assert "[qsd] pinned-h2d armed" in result.stderr


def test_adam_step_value_reads_the_first_state(site: types.ModuleType) -> None:
    class Tensor:
        def __init__(self, value: float) -> None:
            self.value = value

        def item(self) -> float:
            return self.value

    p0, p1 = object(), object()
    inner = types.SimpleNamespace(param_groups=[{"params": [p0, p1]}], state={p1: {"step": Tensor(9.0)}})
    assert site.adam_step_value(types.SimpleNamespace(optimizer=inner)) == 9.0
    inner.state = {}
    assert math.isnan(site.adam_step_value(types.SimpleNamespace(optimizer=inner)))


def test_sitecustomize_is_inert_without_the_switch(tmp_path: Path) -> None:
    result = _run_python(
        """
        import json, sys, sitecustomize
        print(json.dumps({"file": sitecustomize.__file__,
                          "finders": [type(f).__name__ for f in sys.meta_path]}))
        """,
        env={"PYTHONPATH": str(SITECUSTOMIZE.parent), "QSD_METRICS_JSONL": str(tmp_path / "m.jsonl")},
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["file"] == str(SITECUSTOMIZE) and "_PostImportFinder" not in payload["finders"]
    assert "[qsd]" not in result.stderr


def test_sitecustomize_registers_hooks_only_with_the_switch(tmp_path: Path) -> None:
    result = _run_python(
        """
        import json, sitecustomize
        print(json.dumps(sorted(sitecustomize._HOOKS)))
        """,
        env={
            "PYTHONPATH": str(SITECUSTOMIZE.parent),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_METRICS_JSONL": str(tmp_path / "m.jsonl"),
            "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES": "1",
            "QSD_FLEX_DYNAMIC": "1",
            "QSD_PINNED_H2D": "1",
            "QSD_NONFINITE_GUARD": "1",
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        "ray._private.accelerators.amd_gpu",
        "torchspec.models.ops.flex_attention",
        "torchspec.training.checkpoint",
        "torchspec.training.data_fetcher",
        "torchspec.training.dflash_trainer",
        "torchspec.training.optimizer",
        "wandb.sdk.wandb_run",
    ]
    # The DFlash2 CE/L1 observable has its own switch (set only for DFlash2 launches).
    result = _run_python(
        """
        import json, sitecustomize
        print(json.dumps(sorted(sitecustomize._HOOKS)))
        """,
        env={"PYTHONPATH": str(SITECUSTOMIZE.parent), "QSD_SITECUSTOMIZE": "1", "QSD_DFLASH2_COMPONENTS": "1"},
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert {"torchspec.models.dflash2", "torchspec.training.dflash2_trainer"} <= set(json.loads(result.stdout))


def test_sitecustomize_chains_the_shadowed_one(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import os\nos.environ['QSD_TEST_SHADOWED'] = 'ran'\n")
    result = _run_python(
        "import os; print(os.environ.get('QSD_TEST_SHADOWED'))",
        env={"PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), str(other)])},
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ran"


def test_patching_drifted_torchspec_fails_loudly(tmp_path: Path) -> None:
    package = tmp_path / "fakes" / "torchspec" / "training"
    package.mkdir(parents=True)
    (tmp_path / "fakes" / "torchspec" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "checkpoint.py").write_text(
        "def load(actor):\n    return None\n\ndef finalize_load(actor, payload):\n    pass\n"
    )
    result = _run_python(
        "import torchspec.training.checkpoint",
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), str(tmp_path / "fakes")]),
            "QSD_SITECUSTOMIZE": "1",
        },
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "source drift in torchspec.training.checkpoint" in result.stderr and TORCHSPEC_SHORT in result.stderr


TORCHSPEC_SHORT = "076a738"


def _fake_wandb(root: Path, signature: str = "self, data, step=None, commit=None") -> None:
    sdk = root / "wandb" / "sdk"
    sdk.mkdir(parents=True)
    (root / "wandb" / "__init__.py").write_text("from wandb.sdk import wandb_run\n")
    (sdk / "__init__.py").write_text("")
    (sdk / "wandb_run.py").write_text(
        f"CALLS = []\n\nclass Run:\n    def log({signature}):\n        CALLS.append((data, step))\n"
    )


def test_metrics_tee_wraps_wandb_run_log(tmp_path: Path) -> None:
    _fake_wandb(tmp_path / "fakes")
    metrics = tmp_path / "stage" / "metrics.jsonl"
    result = _run_python(
        """
        import wandb
        from wandb.sdk import wandb_run
        run = wandb_run.Run()
        run.log({"train/avg_loss": float("nan"), "train/grad_norm": float("inf"), "train/step": 3})
        run.log({"eval/avg_loss": 0.5}, step=9)
        print(len(wandb_run.CALLS), getattr(wandb_run.Run.log, "__qsd_tee__", False))
        """,
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), str(tmp_path / "fakes")]),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_METRICS_JSONL": str(metrics),
        },
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["2", "True"] and "[qsd] metrics-tee armed" in result.stderr
    first, second = watchdog.read_metrics(metrics)
    assert math.isnan(first["train/avg_loss"]) and first["qsd/optimizer_skipped"] == 1.0 and first["_step"] is None
    assert second["_step"] == 9 and isinstance(second["_timestamp"], float) and second["_pid"] > 0


def test_metrics_tee_refuses_an_unexpected_wandb_signature(tmp_path: Path) -> None:
    _fake_wandb(tmp_path / "fakes", signature="self, payload")
    result = _run_python(
        "import wandb",
        env={
            "PYTHONPATH": os.pathsep.join([str(SITECUSTOMIZE.parent), str(tmp_path / "fakes")]),
            "QSD_SITECUSTOMIZE": "1",
            "QSD_METRICS_JSONL": str(tmp_path / "m.jsonl"),
        },
        cwd=tmp_path,
    )
    assert result.returncode != 0 and "unexpected wandb Run.log signature" in result.stderr


# =========================================================================== training.py


class FakeRunner:
    """Scripted ``docker`` for launch/stop tests; records every argv."""

    def __init__(
        self,
        containers: dict[str, dict[str, Any]] | None = None,
        *,
        after_run: Callable[[FakeRunner], None] | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.containers = containers or {}
        self.after_run = after_run

    def __call__(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        args = [str(a) for a in argv]
        self.calls.append(args)
        if args[:3] == ["docker", "image", "inspect"]:
            return CommandResult(tuple(args), 0, json.dumps(["PATH=/usr/bin", "PYTHONPATH=/opt/amd_smi"]))
        if args[:2] == ["docker", "inspect"]:
            ref = args[-1]
            info = next((c for name, c in self.containers.items() if ref in (name, c.get("Id"))), None)
            if info is None:
                return CommandResult(tuple(args), 1, "", f"Error: No such object: {ref}")
            return CommandResult(tuple(args), 0, json.dumps([info]))
        if args[:2] == ["docker", "run"]:
            if self.after_run is not None:
                self.after_run(self)
            return CommandResult(tuple(args), 0, "cid-123\n")
        if args[:2] == ["docker", "wait"]:
            return CommandResult(tuple(args), 0, "0\n")
        return CommandResult(tuple(args), 0, "")

    def ran(self, *prefix: str) -> list[list[str]]:
        return [call for call in self.calls if call[: len(prefix)] == list(prefix)]


def _container(
    name: str,
    *,
    user: str = "tester",
    run_id: str = "dflash2-quick-1",
    role: str = "train",
    running: bool,
    exit_code: int = 137,
) -> dict[str, Any]:
    return {
        "Id": f"id-{name}",
        "Name": f"/{name}",
        "Config": {"Labels": {"qsd.owner": user, "qsd.run_id": run_id, "qsd.role": role, "qsd.method": "dflash2"}},
        "State": {
            "Running": running,
            "Status": "running" if running else "exited",
            "ExitCode": 0 if running else exit_code,
        },
    }


IDENTITY = RunIdentity(user="tester", method="dflash2", run_id="dflash2-quick-1")


def _stage_tree(tmp_path: Path, *, kind: str = "fresh", trainers: int = 4, extractors: int = 4) -> training.TrainLaunch:
    tmp_path = tmp_path.resolve()
    run_root = tmp_path / "run"
    method_root = run_root / "dflash2"
    lineage = method_root / "lineages" / "L1"
    stage = lineage / "stages" / "main"
    (stage / "logs").mkdir(parents=True)
    data = method_root / "data" / "final"
    data.mkdir(parents=True)
    (data / "train_p2000_abc.parquet").write_bytes(b"PAR1")
    (data / "dev_abc.parquet").write_bytes(b"PAR1")
    model = tmp_path / "models" / "Qwen3-4B"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    torchspec = tmp_path / "TorchSpec"
    (torchspec / "torchspec").mkdir(parents=True)
    (torchspec / "torchspec" / "train_entry.py").write_text("")
    runner_dir = tmp_path / "runner"
    (runner_dir / "python").mkdir(parents=True)
    shutil.copy(SITECUSTOMIZE, runner_dir / "python" / "sitecustomize.py")
    (stage / "draft_config.json").write_text("{}")
    load_path: str | None = None
    if kind == "resume":
        _make_iter(stage / "train" / "checkpoints", 51, global_step=50)
        _track(stage / "train" / "checkpoints", 51)
        load_path = str(stage / "train" / "checkpoints")
    cfg = {
        "model": {
            "target_model_path": str(model.resolve()),
            "draft_model_config": str(stage / "draft_config.json"),
            "initial_draft_model_path": None,
        },
        "dataset": {
            "train_data_path": str(data / "train_p2000_abc.parquet"),
            "eval_data_path": str(data / "dev_abc.parquet"),
        },
        "training": {
            "continual_training": False,
            "load_path": load_path,
            "max_checkpoints": 0,
            "prefetch_depth": 4,
            "training_num_gpus_per_node": trainers,
            "training_num_nodes": 1,
        },
        "inference": {"inference_num_gpus": extractors},
        "logging": {"report_to": "wandb", "wandb_mode": "offline", "wandb_dir": str(stage / "wandb")},
        "output_dir": str(stage / "train"),
        "cache_dir": str(method_root / "torchspec_cache"),
        "model_download_dir": None,
    }
    (stage / "torchspec.yaml").write_text(yaml.safe_dump(cfg))
    return training.prepare_launch(
        IDENTITY,
        image="quark-specdec-dflash-rocm:test",
        gpus=[4, 5, 6, 7, 0, 1, 2, 3][: trainers + extractors],
        stage_dir=stage,
        model_dir=model,
        torchspec_dir=torchspec,
        cache_root=tmp_path / "cache",
        base_digest=DIGEST,
        lineage_root=lineage,
        runner_dir=runner_dir,
        render_gid=993,
        ray_cpus=64,
        runner=FakeRunner(),
    )


def _env(argv: Sequence[str]) -> dict[str, str]:
    return dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-e")


def _volumes(argv: Sequence[str]) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]


def test_train_argv_follows_the_container_contract(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path)
    cfg = training.load_train_config(launch.config_path)
    argv = training.build_train_argv(launch, cfg)
    stage, lineage = launch.stage_dir, launch.lineage_root
    assert argv[:3] == ["docker", "run", "-d"]
    assert argv[argv.index("--name") + 1] == "qsd-tester-dflash2-train-dflash2-quick-1"
    labels = {argv[i + 1] for i, a in enumerate(argv) if a == "--label"}
    assert labels >= {
        "qsd.owner=tester",
        "qsd.run_id=dflash2-quick-1",
        "qsd.method=dflash2",
        "qsd.role=train",
        "qsd.attempt=1",
    }
    for flag in ("--device=/dev/kfd", "--device=/dev/dri", "--ipc=host", "--network=host", "seccomp=unconfined"):
        assert flag in argv
    assert argv[argv.index("video") - 1 : argv.index("video") + 1] == ["--group-add", "video"]
    assert "993" in argv and argv[argv.index("--shm-size") + 1] == "64G"
    assert argv[argv.index("--ulimit") + 1] == "core=0" and argv[argv.index("-w") + 1] == str(stage)
    env = _env(argv)
    assert env["CUDA_VISIBLE_DEVICES"] == "4,5,6,7,0,1,2,3"
    assert not {"HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"} & set(env)
    for key in ("CUDA", "HIP", "ROCR"):
        assert env[f"RAY_EXPERIMENTAL_NOSET_{key}_VISIBLE_DEVICES"] == "1"
    assert json.loads(env["RAY_OVERRIDE_RESOURCES"]) == {"CPU": 64}
    assert env["MC_STORE_MEMCPY"] == "0" and env["VLLM_USE_V2_MODEL_RUNNER"] == "1"
    kernel = tmp_path.resolve() / "cache" / "kernel-cache" / "abababababababab"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == str(kernel / "inductor") and env["TRITON_CACHE_DIR"] == str(
        kernel / "triton"
    )
    runner, torchspec = tmp_path.resolve() / "runner", tmp_path.resolve() / "TorchSpec"
    assert env["PYTHONPATH"] == f"{runner / 'python'}:{torchspec}:/opt/amd_smi"
    assert env["QSD_SITECUSTOMIZE"] == "1" and env["QSD_METRICS_JSONL"] == str(stage / "metrics.jsonl")
    assert env["QSD_EVENTS_JSONL"] == str(stage / "logs" / "qsd_events-01.jsonl")
    assert env["WANDB_MODE"] == "offline" and env["WANDB_DIR"] == str(stage / "wandb")
    assert env["RAY_DEDUP_LOGS"] == "0" and env["QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES"] == "1"
    assert env["QSD_FLEX_DYNAMIC"] == "1" and env["QSD_FINGERPRINT"] == "1" and env["VLLM_ROCM_USE_AITER"] == "0"
    assert env["NUMBA_CACHE_DIR"] == str(kernel / "numba") and env["PYTHONFAULTHANDLER"] == "1"
    assert env["TORCHSPEC_LOG_DIR"] == str(stage / "logs" / "torchspec-01")
    assert "--cap-add=SYS_PTRACE" in argv
    volumes = _volumes(argv)
    # Every host directory is mounted read-only at its own path: no container path is hard-coded.
    for read_only in (tmp_path.resolve() / "models" / "Qwen3-4B", torchspec, runner):
        assert f"{read_only}:{read_only}:ro" in volumes
    assert f"{stage}:{stage}" in volumes and f"{lineage}:{lineage}:ro" in volumes
    data = tmp_path.resolve() / "run" / "dflash2" / "data" / "final"
    cache = tmp_path.resolve() / "run" / "dflash2" / "torchspec_cache"
    assert f"{data}:{data}:ro" in volumes and f"{cache}:{cache}" in volumes and f"{kernel}:{kernel}" in volumes
    assert argv[argv.index("-w") + 1] == str(stage)
    tail = argv[argv.index("--entrypoint") :]
    assert tail == ["--entrypoint", "python3", "quark-specdec-dflash-rocm:test", "-m", "torchspec.train_entry",
                    "--config", str(stage / "torchspec.yaml")]  # fmt: skip
    assert training.config_problems(launch, cfg, training.train_mounts(launch, cfg)) == []


def test_reserved_environment_and_bad_overrides_are_refused(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path)
    cfg = training.load_train_config(launch.config_path)
    for key in ("HIP_VISIBLE_DEVICES", "MC_STORE_MEMCPY", "PYTHONPATH"):
        bad = dataclasses.replace(launch, extra_env=((key, "1"),))
        with pytest.raises(training.TrainLaunchError, match=key):
            training.build_train_argv(bad, cfg)
    ok = dataclasses.replace(launch, extra_env=(("VLLM_ROCM_USE_AITER", "1"), ("QSD_FINGERPRINT", "0")))
    env = _env(training.build_train_argv(ok, cfg))
    assert env["VLLM_ROCM_USE_AITER"] == "1" and env["QSD_FINGERPRINT"] == "0"
    for override in ("training.seed", "model.initial_draft_model_path=/drafts/x"):
        bad = dataclasses.replace(launch, overrides=(override,))
        with pytest.raises(training.TrainLaunchError):
            training.build_train_argv(bad, cfg)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c, s: c["model"].update(initial_draft_model_path="/drafts/public"), "cold-start only"),
        (lambda c, s: c["training"].update(max_checkpoints=3), "max_checkpoints must be 0"),
        (lambda c, s: c["training"].update(prefetch_depth=0), "prefetch_depth must be >= 1"),
        (lambda c, s: c["logging"].update(wandb_mode="online"), "wandb_mode=offline"),
        (lambda c, s: c.update(output_dir=str(s / "elsewhere")), "output_dir must be"),
        (lambda c, s: c["model"].update(target_model_path=str(s.parent / "Qwen3-8B")), "target_model_path must be"),
        (lambda c, s: c["dataset"].update(train_data_path="/nowhere/train.parquet"), "not visible"),
        (lambda c, s: c["dataset"].update(train_data_path="relative.parquet"), "absolute path"),
        (lambda c, s: c["logging"].update(wandb_dir=str(s.parent.parent / "wandb")), "not writable"),
        (lambda c, s: c.update(cache_dir="/var/tmp/qsd_cache_outside"), "not writable"),
        (lambda c, s: c["inference"].update(inference_num_gpus=2), "GPUs"),
    ],
)
def test_config_problems_name_the_fix(
    tmp_path: Path, mutate: Callable[[dict[str, Any], Path], None], message: str
) -> None:
    launch = _stage_tree(tmp_path)
    cfg = training.load_train_config(launch.config_path)
    mutate(cfg, launch.stage_dir)
    problems = training.config_problems(launch, cfg, training.train_mounts(launch, cfg))
    assert any(message in p for p in problems), problems


def test_load_path_must_stay_inside_the_lineage_and_out_of_controls(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, kind="resume")
    cfg = training.load_train_config(launch.config_path)
    mounts = training.train_mounts(launch, cfg)
    assert training.config_problems(launch, cfg, mounts) == []
    outside = _make_iter(tmp_path / "foreign" / "checkpoints", 9)
    rogue = launch.stage_dir / "rogue_root"
    rogue.mkdir()
    (rogue / "iter_0000009").symlink_to(outside, target_is_directory=True)
    _track(rogue, 9)
    cfg["training"]["load_path"] = str(rogue)
    problems = training.config_problems(launch, cfg, mounts)
    assert any("outside the lineage root" in p for p in problems), problems
    controls = launch.stage_dir.parents[3] / "controls"
    controls.mkdir()
    cfg = training.load_train_config(launch.config_path)
    cfg["dataset"]["eval_data_path"] = str(controls / "x.parquet")
    extra = dataclasses.replace(launch, read_only=(controls,))
    problems = training.config_problems(extra, cfg, training.train_mounts(extra, cfg), forbidden_roots=[controls])
    assert any("never a training input" in p for p in problems), problems


def test_launch_kind_and_world_size() -> None:
    assert training.launch_kind({"training": {"continual_training": False, "load_path": None}}) == "fresh"
    assert training.launch_kind({"training": {"continual_training": False, "load_path": "/x"}}) == "resume"
    assert training.launch_kind({"training": {"load_path": None}}) == "fresh"
    # A run trains from scratch and only resumes its own checkpoints: continual_training must stay off.
    for load_path in ("/x", None):
        with pytest.raises(training.TrainLaunchError, match="continual_training must be false"):
            training.launch_kind({"training": {"continual_training": True, "load_path": load_path}})
    with pytest.raises(training.TrainLaunchError, match="continual_training must be false"):
        training.launch_kind({"training": {"continual_training": "yes", "load_path": None}})
    assert training.world_size_of({"training": {"training_num_gpus_per_node": 5}}) == 5
    assert training.launch_kind_for_plan(types.SimpleNamespace(load_path=Path("/x"))) == "resume"
    assert training.launch_kind_for_plan(types.SimpleNamespace(load_path=None)) == "fresh"


def test_host_fact_helpers(tmp_path: Path) -> None:
    assert 1 <= training.ray_cpu_budget() <= 64 and training.ray_cpu_budget(cap=1) == 1
    assert training.digest_key(DIGEST) == "ab" * 8
    with pytest.raises(ValueError):
        training.digest_key("latest")
    (tmp_path / "logs").mkdir()
    assert training.latest_train_log(tmp_path) is None and training.next_attempt(tmp_path) == 1
    for n in (1, 2, 10):
        (tmp_path / "logs" / f"train-{n:02d}.log").write_text("")
    assert training.latest_train_log(tmp_path) == tmp_path / "logs" / "train-10.log"
    assert training.next_attempt(tmp_path) == 11


def test_start_records_the_launch_and_refuses_bad_configs(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path)
    runner = FakeRunner()
    started = training.start_train_container(launch, runner=runner, clock=lambda: 1_700_000_000.0)
    assert started.kind == "fresh" and started.container_id == "cid-123" and runner.ran("docker", "run")
    record = json.loads(training.launch_records_path(launch.stage_dir).read_text())
    assert record["event"] == "start" and record["attempt"] == 1 and record["kind"] == "fresh"
    assert record["sitecustomize_sha256"] == checkpoints.file_sha256(SITECUSTOMIZE)
    assert (launch.kernel_cache_dir / "inductor").is_dir()

    cfg = training.load_train_config(launch.config_path)
    cfg["training"]["max_checkpoints"] = 2
    launch.config_path.write_text(yaml.safe_dump(cfg))
    runner = FakeRunner()
    with pytest.raises(training.TrainLaunchError, match="max_checkpoints"):
        training.start_train_container(launch, runner=runner)
    assert not runner.ran("docker", "run")


def test_start_replaces_a_stale_container_but_never_a_running_or_foreign_one(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path)
    name = launch.container_name
    runner = FakeRunner({name: _container(name, running=False)})
    training.start_train_container(launch, runner=runner)
    assert runner.ran("docker", "rm", "-f", f"id-{name}") and runner.ran("docker", "run")
    with pytest.raises(training.TrainLaunchError, match="still running"):
        training.start_train_container(launch, runner=FakeRunner({name: _container(name, running=True)}))
    with pytest.raises(ForeignContainerError):
        training.start_train_container(launch, runner=FakeRunner({name: _container(name, user="other", running=False)}))


def test_resume_preconditions(tmp_path: Path) -> None:
    resume = _stage_tree(tmp_path / "a", kind="resume")
    assert training.start_train_container(resume, runner=FakeRunner()).kind == "resume"
    assert training.resume_overrides(resume.stage_dir) == (
        f"training.load_path={resume.stage_dir / 'train' / 'checkpoints'}",
        "training.continual_training=false",
    )
    shutil.rmtree(resume.stage_dir / "train" / "checkpoints" / "iter_0000051" / "optimizer")
    with pytest.raises(training.TrainLaunchError, match="incomplete"):
        training.start_train_container(resume, runner=FakeRunner())

    wrong = _stage_tree(tmp_path / "b", kind="resume")
    cfg = training.load_train_config(wrong.config_path)
    cfg["training"]["continual_training"] = True
    wrong.config_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(training.TrainLaunchError, match="continual_training must be false"):
        training.start_train_container(wrong, runner=FakeRunner())


def test_resume_via_overrides_is_validated_as_a_resume(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, kind="resume")
    cfg = training.load_train_config(launch.config_path)
    cfg["training"].update(load_path=None, continual_training=False)  # the first launch's file, unchanged
    launch.config_path.write_text(yaml.safe_dump(cfg))
    relaunch = dataclasses.replace(launch, overrides=training.resume_overrides(launch.stage_dir))
    effective = training.effective_config(relaunch)
    assert effective["training"]["load_path"] == str(launch.checkpoints_root)
    assert effective["training"]["continual_training"] is False
    runner = FakeRunner()
    assert training.start_train_container(relaunch, runner=runner).kind == "resume"
    argv = runner.ran("docker", "run")[0]
    assert argv[-2:] == [f"training.load_path={launch.checkpoints_root}", "training.continual_training=false"]
    with pytest.raises(training.TrainLaunchError, match="key=value"):
        training.apply_overrides({}, ["training.seed"])


def test_stop_is_label_guarded(tmp_path: Path) -> None:
    name = IDENTITY.container_name("train")
    runner = FakeRunner({name: _container(name, running=True)})
    assert "stopped" in training.stop_train_container(name, IDENTITY, reason="watchdog: disk", runner=runner)
    assert runner.ran("docker", "stop", "-t", "120", f"id-{name}")
    runner = FakeRunner({name: _container(name, running=True)})
    assert "SIGKILL" in training.stop_train_container(name, IDENTITY, kill=True, runner=runner)
    assert runner.ran("docker", "kill", "--signal", "KILL", f"id-{name}")
    for foreign in (_container(name, user="someone", running=True), _container(name, role="spec", running=True)):
        runner = FakeRunner({name: foreign})
        with pytest.raises(ForeignContainerError):
            training.stop_train_container(name, IDENTITY, runner=runner)
        assert not runner.ran("docker", "stop") and not runner.ran("docker", "kill")
    assert "already stopped" in training.stop_train_container(
        name, IDENTITY, runner=FakeRunner({name: _container(name, running=False)})
    )
    assert "not found" in training.stop_train_container(name, IDENTITY, runner=FakeRunner())


def test_kill_accepts_a_missed_exit_event_once_the_container_exited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``docker kill`` of a GPU container can fail with 'did not receive an exit event'.
    The signal was still delivered, so the stop waits for the real exit; other errors or a never-exiting container raise."""
    monkeypatch.setattr(training.time, "sleep", lambda _s: None)
    name = IDENTITY.container_name("train")
    missed = "Error response from daemon: Cannot kill container: id: tried to kill container, but did not receive an exit event"

    class Delayed(FakeRunner):
        def __init__(self, exits_after: int | None, stderr: str = missed) -> None:
            super().__init__({name: _container(name, running=True)})
            self.exits_after, self.stderr, self.inspects = exits_after, stderr, 0

        def __call__(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
            args = [str(a) for a in argv]
            if args[:2] == ["docker", "kill"]:
                self.calls.append(args)
                return CommandResult(tuple(args), 1, "", self.stderr)
            if args[:2] == ["docker", "inspect"]:
                self.inspects += 1
                if self.exits_after is not None and self.inspects > self.exits_after:
                    self.containers[name] = _container(name, running=False, exit_code=137)
            return super().__call__(argv, timeout=timeout)

    note = training.stop_train_container(name, IDENTITY, kill=True, runner=Delayed(3))
    assert "SIGKILL" in note and "missed the exit event" in note and "137" in note

    with pytest.raises(CommandError, match="permission denied"):
        training.stop_train_container(name, IDENTITY, kill=True, runner=Delayed(3, stderr="permission denied"))

    ticks = iter(float(t) for t in range(10_000))
    monkeypatch.setattr(training.time, "monotonic", lambda: next(ticks))
    with pytest.raises(CommandError, match="did not receive an exit event"):
        training.stop_train_container(name, IDENTITY, kill=True, runner=Delayed(None))


class _FakeProcess:
    def __init__(self, data: bytes) -> None:
        self.stdout = io.BufferedReader(io.BytesIO(data))  # type: ignore[arg-type]

    def poll(self) -> int | None:
        return 0

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def terminate(self) -> None:
        pass


def test_log_follower_copies_bytes_and_splits_lines(tmp_path: Path) -> None:
    data = b"first\nprogress 1\rprogress 2\r\n" + "caf\u00e9\n".encode() + b"tail-without-newline"
    seen: list[str] = []
    calls: list[list[str]] = []

    def popen(argv: list[str], **kwargs: Any) -> _FakeProcess:
        calls.append(argv)
        return _FakeProcess(data)

    follower = training.LogFollower("qsd-x", tmp_path / "logs" / "train-01.log", on_line=seen.append, popen=popen)
    assert follower.start().join(timeout=10)
    assert calls == [["docker", "logs", "-f", "qsd-x"]]
    assert (tmp_path / "logs" / "train-01.log").read_bytes() == data
    assert seen == ["first", "progress 1", "progress 2", "caf\u00e9", "tail-without-newline"]


# ---- post-run verification


def _log_lines(kind: str, *, world: int = 2, completed: bool = True, skip: int | None = None) -> list[str]:
    digest = checkpoints.file_sha256(SITECUSTOMIZE)
    lines = [
        f"(TrainerActor pid={10 + r}) [qsd] adamw-patch armed (torchspec 076a738 sources verified) sitecustomize_sha256={digest}"
        for r in range(world)
    ]
    lines += [
        "[qsd] metrics-tee armed -> /run/stage/metrics.jsonl",
        "(TrainerActor pid=10) [qsd] adam-step observable armed",
        # Opt-in patches the training env arms (QSD_FLEX_DYNAMIC, QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES, QSD_PINNED_H2D).
        "(pid=4881) [qsd] flex-dynamic armed (flex_attention compiled with dynamic=True)",
        "(raylet) [qsd] ray-amd-visible-devices armed (CUDA_VISIBLE_DEVICES selects Ray's GPUs)",
        "(TrainerActor pid=10) [qsd] pinned-h2d armed (prefetched batches pinned before the host-to-device copy)",
        "(TrainerActor pid=10) [qsd] nonfinite-guard armed (non-finite target hidden states neutralize their sample)",
        "[qsd] dflash2-components armed",
    ]
    if kind == "resume":
        lines += [
            f"(TrainerActor pid={10 + r}) INFO Loaded model from /s/train/checkpoints/iter_0000051/model"
            for r in range(world)
        ]
        lines += [
            "INFO Loaded optimizer from /s/iter_0000051/optimizer",
            "INFO Restored fp32 master params from checkpoint",
        ]
        lines += [
            f"(TrainerActor pid={10 + r}) [qsd] adamw-restore ok n_states=210 step=48 rank={r}" for r in range(world)
        ]
        lines += ["INFO Loaded LR scheduler from /s/iter_0000051/lr_scheduler"]
        expected = (50 % 30) * 16 if skip is None else skip
        lines += [
            f"(AsyncTrainingController pid=5) INFO Prepared dataset (2000 samples, seed 7+1, length group 32, skipped {expected})",
            "INFO Starting: num_steps=125, num_epochs=1, steps_per_epoch=30, global_batch_size=16, accumulation_steps=2",
            "INFO Resuming from step 50 (epoch 2)",
        ]
    else:
        lines += ["INFO Prepared dataset (2000 samples, seed 7+0, length group 32)"]
    lines += ["INFO TRAIN_STEP step=51 loss=1.1", "\rTraining:  41%|####      | 51/125"]
    if completed:
        lines += [
            "INFO Saved checkpoint to /s/train/checkpoints/iter_0000126",
            "INFO Training completed: 125 steps in 99.0s",
        ]
    return lines


@pytest.mark.parametrize("kind", ["fresh", "resume"])
def test_clean_logs_pass(kind: str) -> None:
    problems, facts = training.scan_training_log(
        _log_lines(kind),
        kind=kind,  # type: ignore[arg-type]
        world_size=2,
        expect_completed=True,
        sitecustomize_sha256=checkpoints.file_sha256(SITECUSTOMIZE),
    )
    assert problems == [], problems
    if kind == "resume":
        assert facts["resumed_from_step"] == 50 and facts["first_prepared_skip"] == 320
        assert facts["adamw_restore"]["1"] == {"n_states": 210, "step": 48}


def test_log_problems_are_specific() -> None:
    def scan(lines: list[str], kind: str = "resume", **kw: Any) -> str:
        problems, _ = training.scan_training_log(lines, kind=kind, world_size=2, expect_completed=True, **kw)  # type: ignore[arg-type]
        return "\n".join(problems)

    lines = _log_lines("resume")
    assert "ranks [0], expected [0, 1]" in scan([line for line in lines if "rank=1" not in line])
    assert "did not print 'Loaded LR scheduler from'" in scan([line for line in lines if "LR scheduler" not in line])
    assert "skipped 999 samples" in scan(_log_lines("resume", skip=999))
    assert "(lossy)" in scan([*lines, "INFO Synced optimizer fp32 master params from bf16 model weights (lossy)"])
    assert "Pool insufficient" in scan([*lines, "WARNING Pool insufficient for dispatch"])
    assert "sitecustomize did not run" in scan([line for line in lines if "[qsd]" not in line])
    assert "expected" in scan(lines, sitecustomize_sha256="0" * 64)
    assert "it must not load anything" in scan(_log_lines("resume"), kind="fresh")
    assert "a fresh start printed '[qsd] adamw-fresh'" in scan(
        [*_log_lines("fresh"), "[qsd] adamw-fresh (continue) n_params=210 parent_iteration=301 rank=0"], kind="fresh"
    )
    assert "it started with an empty optimizer" in scan([*lines, "[qsd] adamw-fresh rank=0"])
    assert "Training completed" in scan(_log_lines("fresh", completed=False), kind="fresh")
    problems, _ = training.scan_training_log(
        _log_lines("fresh", completed=False), kind="fresh", world_size=2, expect_completed=False
    )
    assert problems == []


def test_events_cross_check(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    assert "was not written" in training.scan_events(path, kind="resume", world_size=2)[0][0]
    rows = [
        {"event": "adamw-patch", "status": "armed", "rank": 0},
        {"event": "adamw-restore", "status": "ok", "rank": 0},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    problems, facts = training.scan_events(path, kind="resume", world_size=2)
    assert "ranks [0], expected [0, 1]" in problems[0] and facts["ok_ranks"] == [0]
    with path.open("a") as handle:
        handle.write(json.dumps({"event": "adamw-restore", "status": "ok", "rank": 1}) + "\n")
        handle.write(json.dumps({"event": "adamw-restore", "status": "failed", "rank": 1, "reason": "x"}) + "\n")
    problems, _ = training.scan_events(path, kind="resume", world_size=2)
    assert len(problems) == 1 and "patch event failed" in problems[0]
    assert training.scan_events(path, kind="fresh", world_size=2)[0][-1].startswith("a fresh start")


def _fp(tag: str, step: int, *, seed: str = "s", adam_states: int = 2) -> dict[str, Any]:
    return {
        "event": "fingerprint",
        "tag": tag,
        "rank": 0,
        "global_step": step,
        "adam_states": adam_states,
        "model_sha256": f"m-{seed}",
        "fp32_master_sha256": f"f-{seed}",
        "adam_sha256": f"a-{seed}" if adam_states else None,
    }


def _events(path: Path, *events: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")
    return path


def test_fingerprints_prove_an_exact_resume(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    _events(
        stage / "logs" / "qsd_events-01.jsonl", _fp("after-save step=40", 40, seed="x"), _fp("after-save step=50", 50)
    )
    mine = _events(stage / "logs" / "qsd_events-02.jsonl", {"event": "fingerprint", "rank": 1, "tag": "after-load"})
    problems, _ = training.scan_fingerprints(stage_dir=stage, kind="resume", events_path=mine)
    assert "no after-load fingerprint" in problems[0]
    _events(mine, _fp("after-load", 50))
    problems, facts = training.scan_fingerprints(stage_dir=stage, kind="resume", events_path=mine)
    assert problems == [] and facts["matched"]["tag"] == "after-save step=50"
    bad = _events(stage / "logs" / "qsd_events-03.jsonl", {**_fp("after-load", 50), "adam_sha256": "a-empty"})
    problems, _ = training.scan_fingerprints(stage_dir=stage, kind="resume", events_path=bad)
    assert "['adam_sha256']" in problems[0]
    lost = _events(stage / "logs" / "qsd_events-04.jsonl", _fp("after-load", 45))
    problems, _ = training.scan_fingerprints(stage_dir=stage, kind="resume", events_path=lost)
    assert "unproven" in problems[0]
    assert training.scan_fingerprints(stage_dir=stage, kind="fresh", events_path=lost)[0] == []


def test_a_resume_without_an_earlier_save_fingerprint_is_unproven(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    mine = _events(stage / "logs" / "qsd_events-02.jsonl", _fp("after-load", 50))
    problems, _ = training.scan_fingerprints(stage_dir=stage, kind="resume", events_path=mine)
    assert "unproven" in problems[0]
    assert training.saved_fingerprint(stage, 50) is None


def test_metrics_checks_lr_continuity_across_a_resume() -> None:
    earlier = [_train(s, 10.0 + s, **{"train/lr": 1e-4 * s}) for s in range(48, 56)]
    later = [_train(s, 100.0 + s, **{"train/lr": 1e-4 * s}) for s in range(51, 60)]
    problems, facts = training.scan_metrics(earlier + later, kind="resume", since=100.0, expect_completed=True)
    assert problems == [] and facts["first_global_step"] == 51
    later[1]["train/lr"] = 0.0
    problems, _ = training.scan_metrics(earlier + later, kind="resume", since=100.0, expect_completed=True)
    assert "scheduler state was not restored" in problems[0]
    problems, _ = training.scan_metrics(
        [_train(1, 200.0, **{"train/avg_loss": float("nan")})], kind="fresh", since=100.0, expect_completed=True
    )
    assert "non-finite" in problems[0]
    assert "tee did not run" in training.scan_metrics([], kind="fresh", since=0.0, expect_completed=True)[0][0]


def _write_attempt(launch: training.TrainLaunch, kind: str, *, world: int, t0: float = 5000.0) -> None:
    launch.log_path.parent.mkdir(parents=True, exist_ok=True)
    launch.log_path.write_text("\n".join(_log_lines(kind, world=world)) + "\n")
    ok_event = "adamw-restore" if kind == "resume" else None
    events = [{"event": "adamw-patch", "status": "armed", "rank": r} for r in range(world)]
    if ok_event:
        events += [{"event": ok_event, "status": "ok", "rank": r} for r in range(world)]
    if kind == "resume":
        _events(launch.stage_dir / "logs" / "qsd_events-00.jsonl", _fp("after-save step=50", 50))
        events.append(_fp("after-load", 50))
    else:
        events.append(_fp("fresh-init", 0, adam_states=0))
    launch.events_path.write_text("".join(json.dumps(e) + "\n" for e in events))
    root = launch.checkpoints_root
    _make_iter(root, 126, global_step=125)
    _track(root, 126)
    start = 52 if kind == "resume" else 1
    with launch.metrics_path.open("a") as handle:
        for step in range(start, 126):
            handle.write(json.dumps(_train(step, t0 + step)) + "\n")


@pytest.mark.parametrize("kind", ["fresh", "resume"])
def test_verify_training_run_end_to_end(tmp_path: Path, kind: str) -> None:
    launch = _stage_tree(tmp_path, kind=kind, trainers=2, extractors=2)
    _write_attempt(launch, kind, world=2)
    result = training.verify_training_run(
        stage_dir=launch.stage_dir,
        log_path=launch.log_path,
        kind=kind,  # type: ignore[arg-type]
        world_size=2,
        expect_completed=True,
        num_train_steps=125,
        events_path=launch.events_path,
        since=5000.0,
        sitecustomize_sha256=checkpoints.file_sha256(SITECUSTOMIZE),
        require_fingerprints=True,
    )
    assert result.ok, result.problems
    assert result.raise_for_problems() is result
    wrong = training.verify_training_run(
        stage_dir=launch.stage_dir,
        log_path=launch.log_path,
        kind=kind,  # type: ignore[arg-type]
        world_size=2,
        expect_completed=True,
        num_train_steps=200,
    )
    assert any("expected 200" in p for p in wrong.problems)
    with pytest.raises(training.TrainingVerificationError):
        wrong.raise_for_problems()


def test_run_training_attempt_launches_watches_and_verifies(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, trainers=2, extractors=2)
    name = launch.container_name
    # The container "runs" while these records are appended: timestamps after the launch.
    _write_attempt(launch, "fresh", world=2, t0=time.time() + 60.0)
    launch.log_path.unlink()  # the follower writes it from "docker logs"
    log_bytes = ("\n".join(_log_lines("fresh", world=2)) + "\n").encode()

    def finished(runner: FakeRunner) -> None:
        runner.containers[name] = _container(name, running=False, exit_code=0)

    runner = FakeRunner(after_run=finished)
    alert_path = launch.stage_dir.parents[3] / "ALERT.json"
    result = training.run_training_attempt(
        launch,
        alert_path=alert_path,
        watchdog_config=watchdog.WatchdogConfig(min_free_bytes=0),
        check_gpu_load=False,
        expect_completed=True,
        num_train_steps=125,
        runner=runner,
        popen=lambda argv, **kw: _FakeProcess(log_bytes),
        poll_interval_s=0.01,
    )
    assert result.watchdog is not None and result.watchdog.status == "finished"
    assert result.exit_code == 0 and result.verification.ok, result.verification.problems
    assert result.ok and launch.log_path.read_bytes() == log_bytes
    assert runner.ran("docker", "wait", "cid-123")
    finish = json.loads(training.launch_records_path(launch.stage_dir).read_text().splitlines()[-1])
    assert finish["event"] == "finish" and finish["verified"] is True

    watchdog.write_alert(alert_path, watchdog.Alert(rule="disk", message="low", time=1.0), action="stopped")
    with pytest.raises(training.TrainLaunchError, match="unacknowledged watchdog alert"):
        training.run_training_attempt(launch, alert_path=alert_path, runner=runner)


def test_retention_deletes_root_owned_files_through_a_labelled_tool_container(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, kind="resume")
    root = launch.checkpoints_root
    for iteration in (101, 151):
        _make_iter(root, iteration)
    _track(root, 151)
    runner = FakeRunner()
    plan = training.retain_stage_checkpoints(
        launch.stage_dir, run_root=tmp_path / "run", identity=IDENTITY, image="img:tag", runner=runner
    )
    assert [a.iteration for a in plan.changes] == [51]
    run = runner.ran("docker", "run")[0]
    assert run[run.index("--name") + 1] == "qsd-tester-dflash2-tool-retention-dflash2-quick-1"
    assert "--rm" in run and "--network=none" in run and "--device=/dev/kfd" not in run
    assert run[-3:] == ["-rf", "--", str(root / "iter_0000051")] and run[-5:-3] == ["rm", "img:tag"]
    assert f"{root}:{root}" in _volumes(run)
    audit = [json.loads(line) for line in (launch.stage_dir / "logs" / "retention.jsonl").read_text().splitlines()]
    assert audit[0]["action"] == "delete" and audit[0]["iteration"] == 51


# =========================================================================== integration: one implementation each


def test_lineage_delegates_completeness_hashing_and_tracker_to_checkpoints(tmp_path: Path) -> None:
    from quark.experimental.speculative_decoding.dflash_family import lineage

    directory = _make_iter(tmp_path / "ckpt", 7, global_step=6)
    assert lineage.checkpoint_problems(directory) == [] and lineage.checkpoint_is_complete(directory)
    # The stricter rule of checkpoints.py applies to lineage decisions too: a .metadata without a shard.
    (directory / "optimizer" / "__0_0.distcp").write_bytes(b"")
    assert lineage.checkpoint_problems(directory) == ["optimizer/*.distcp"]
    (directory / "optimizer" / "__0_0.distcp").write_bytes(b"x")
    (directory / "meta.json").write_text(json.dumps({"iteration": 8, "global_step": 6}))
    assert lineage.checkpoint_problems(directory) == ["meta.json iteration"]
    assert lineage.checkpoint_problems(tmp_path / "ckpt" / "not_an_iter") != []
    assert lineage.TRACKER_FILE == checkpoints.TRACKER_FILE
    assert lineage.CHECKPOINT_REQUIRED == checkpoints.REQUIRED_ENTRIES
    tree = _make_iter(tmp_path / "other", 3)
    assert lineage.tree_sha256(tree) == checkpoints.tree_sha256(tree) == checkpoints.checkpoint_sha256(tree)
    assert lineage.tree_sha256(tree / "rng.pt") == checkpoints.file_sha256(tree / "rng.pt")
    with pytest.raises(ValueError, match="does not exist"):
        lineage.tree_sha256(tmp_path / "missing")
    status = checkpoints.inspect_checkpoint(directory)
    assert status.problem_labels == ("meta.json iteration",) and not status.exportable


def test_planned_candidates_are_quantile_saves_plus_the_stage_final() -> None:
    assert checkpoints.planned_candidates(125, 15) == (31, 61, 91, 126)  # a short run: saves every 15 steps
    assert checkpoints.planned_candidates(2344, 293) == (587, 1173, 1759, 2345)  # 2,344 steps at GBS 128
    assert checkpoints.planned_candidates(10, 20) == (11,)  # no save before the final one
    assert checkpoints.planned_candidates(125, 15, max_model_only=1) == (126,)
    assert checkpoints.planned_candidates(125, 15, max_model_only=0) == ()
    assert checkpoints.iteration_after_step(125) == 126
    with pytest.raises(ValueError):
        checkpoints.planned_candidates(0, 15)


def test_saves_after_the_tracker_are_interrupted_leftovers(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    assert checkpoints.saves_after_tracker(root) == []
    _make_iter(root, 46, global_step=45)
    _make_iter(root, 61, global_step=60, omit=("meta.json", "rng.pt"))  # killed in the pre-save eval/save
    _make_iter(root, 76, global_step=75)  # complete-looking, but the tracker was never moved
    assert checkpoints.saves_after_tracker(root) == []  # no tracker: nothing is known to be stale
    _track(root, 46)
    assert [s.iteration for s in checkpoints.saves_after_tracker(root)] == [61, 76]


def test_an_unfinished_run_never_loses_its_resume_target(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    live = run_root / "live" / "checkpoints"
    for iteration in (11, 21):
        _make_iter(live, iteration)
    _track(live, 21)
    action = checkpoints.RetentionAction("prune-optimizer", live / "iter_0000021", 21, "test")
    with pytest.raises(checkpoints.RetentionScopeError, match="resume target"):
        checkpoints.apply_retention(checkpoints.RetentionPlan(live.resolve(), run_root.resolve(), (action,)))


# ---- watchdog: bring-up findings


def test_process_crashes_and_gpu_core_dumps_trip_until_completion() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    alert = state.observe_log_line("(TrainerActor pid=7) Fatal Python error: Segmentation fault", 1.0)
    assert alert is not None and alert.rule == "process-crash"
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    assert state.observe_log_line("GPU core dump failed", 1.0).rule == "gpu-fault"  # type: ignore[union-attr]
    done = watchdog.WatchdogState(watchdog.WatchdogConfig(), start_time=0.0)
    done.observe_log_line("INFO Training completed: 125 steps in 99.0s", 1.0)
    assert done.observe_log_line("(VllmEngine pid=9) Fatal Python error: Aborted", 2.0) is None
    problems, _ = training.scan_training_log(
        [*_log_lines("fresh"), "(pid=3) Fatal Python error: Aborted"], kind="fresh", world_size=2, expect_completed=True
    )
    assert problems == []  # after "Training completed:" a teardown crash is not a training failure
    problems, _ = training.scan_training_log(
        [*_log_lines("fresh", completed=False), "(pid=3) Fatal Python error: Aborted"],
        kind="fresh",
        world_size=2,
        expect_completed=False,
    )
    assert any("Fatal Python error" in p for p in problems)


def test_save_progress_is_read_from_the_training_log() -> None:
    state = watchdog.WatchdogState(watchdog.WatchdogConfig(save_interval=15, num_train_steps=125), start_time=0.0)
    for line, pending in (
        ("INFO TRAIN_STEP step=14 loss=1.0", None),
        ("INFO TRAIN_STEP step=15 loss=1.0", 15),  # the pre-save eval of step 15 runs now
        ("INFO Step 15 eval: loss=1.0, acc=0.5, sim_acc_len=1.2", 15),
        ("INFO Saving checkpoint at step 15...", 15),
        ("(TrainerActor pid=1) INFO Saved checkpoint to /r/train/checkpoints/iter_0000016", None),
        ("INFO TRAIN_STEP step=125 loss=1.0", 125),  # the final step always saves
        ("INFO Saving final checkpoint at step 125...", 125),
        ("INFO Saved checkpoint to /r/train/checkpoints/iter_0000126", None),
    ):
        state.observe_log_line(line, 0.0)
        assert state.save_pending == pending, line
    assert state.summary()["saved_step"] == 125


def _deferral_loop(tmp_path: Path, clock: _Clock, lines: list[str], *, grace: float = 600.0) -> watchdog.WatchdogLoop:
    tmp_path.mkdir(parents=True, exist_ok=True)
    log = tmp_path / "train-01.log"
    log.write_text("".join(line + "\n" for line in lines))
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("")
    loop = watchdog.WatchdogLoop(
        watchdog.WatchdogConfig(save_interval=10, stall_timeout_s=60.0, save_grace_s=grace),
        metrics_path=metrics,
        alert_path=tmp_path / "ALERT.json",
        log_path=log,
        container_probe=lambda: (True, None),
        stop_action=lambda alert: f"stopped ({alert.rule})",
        clock=clock,
        sleep=clock.sleep,
        poll_interval_s=30.0,
    )
    with metrics.open("a") as handle:
        for step in range(1, 11):
            handle.write(json.dumps(_train(step, clock.now)) + "\n")
    return loop


def test_speed_alerts_wait_for_a_running_save_but_faults_do_not(tmp_path: Path) -> None:
    log_lines = [f"INFO TRAIN_STEP step={s} loss=1.0" for s in range(1, 11)]
    # Step 10 is a save step: its pre-save eval and save run while the stall rule fires (60 s).
    clock = _Clock()
    loop = _deferral_loop(tmp_path / "save", clock, log_lines)
    progress: list[str] = []

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        with (tmp_path / "save" / "train-01.log").open("a") as handle:
            if clock.now >= 1120.0 and "saving" not in progress:
                progress.append("saving")
                handle.write("INFO Saving checkpoint at step 10...\n")
            if clock.now >= 1300.0 and "saved" not in progress:
                progress.append("saved")
                handle.write("INFO Saved checkpoint to /r/train/checkpoints/iter_0000011\n")

    loop.sleep = sleep
    outcome = loop.run()
    assert outcome.status == "alert" and outcome.alert is not None and outcome.alert.rule == "stall"
    assert outcome.alert.evidence["saved_step"] == 10 and outcome.alert.evidence["deferred_for_save_s"] >= 240.0
    assert outcome.action == "stopped (stall)" and progress == ["saving", "saved"]
    assert [a["rule"] for a in outcome.summary["alerts"]] == ["stall"]  # held, not raised again every poll

    # A fault never waits for the save.
    clock = _Clock()
    outcome = _deferral_loop(tmp_path / "fault", clock, [*log_lines, "Memory access fault by GPU node-2"]).run()
    assert outcome.alert is not None and outcome.alert.rule == "gpu-fault"
    assert "deferred_for_save_s" not in outcome.alert.evidence

    # The grace period is bounded.
    clock = _Clock()
    outcome = _deferral_loop(tmp_path / "grace", clock, log_lines, grace=120.0).run()
    assert outcome.alert is not None and outcome.alert.rule == "stall"
    assert outcome.alert.evidence["deferred_for_save_s"] >= 120.0 and outcome.alert.evidence["saved_step"] is None


@pytest.mark.parametrize("completed", [True, False])
def test_a_held_speed_alert_is_dropped_only_when_training_completed(tmp_path: Path, completed: bool) -> None:
    log_lines = [f"INFO TRAIN_STEP step={s} loss=1.0" for s in range(1, 11)]
    clock = _Clock()
    loop = _deferral_loop(tmp_path, clock, log_lines)  # the stall rule fires during step 10's save
    state = {"exited": False}
    loop.container_probe = lambda: (not state["exited"], 0 if state["exited"] else None)

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.now >= 1120.0 and not state["exited"]:
            state["exited"] = True
            with (tmp_path / "train-01.log").open("a") as handle:
                handle.write(
                    "INFO Training completed: 125 steps\n" if completed else "INFO Saving checkpoint at step 10...\n"
                )

    loop.sleep = sleep
    outcome = loop.run()
    if completed:
        # The stage finished cleanly: the held alert is a note, and no ALERT.json blocks the next launch.
        assert outcome.status == "finished" and outcome.alert is None and not (tmp_path / "ALERT.json").exists()
        assert outcome.summary["dropped_alert"]["rule"] == "stall"
    else:
        assert outcome.status == "alert" and outcome.alert is not None and outcome.alert.rule == "stall"
        assert (tmp_path / "ALERT.json").is_file()


def test_checkpoint_hook_runs_once_per_new_complete_checkpoint(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    _make_iter(root, 16, global_step=15)
    _track(root, 16)  # an earlier attempt's checkpoint: not new for this loop
    seen: list[int] = []
    probes = iter(range(100))

    def container() -> tuple[bool, int | None]:
        step = next(probes)
        if step == 1:
            _make_iter(root, 31, global_step=30, omit=("meta.json",))
            _track(root, 31)  # tracker moved, meta.json not rewritten yet
        if step == 2:
            _make_iter(root, 31, global_step=30)
        if step == 3:
            _make_iter(root, 46, global_step=45)
            _track(root, 46)
        return step < 5, None if step < 5 else 0

    def hook(status: checkpoints.CheckpointStatus) -> None:
        seen.append(status.iteration)
        if status.iteration == 46:
            raise RuntimeError("retention container failed")

    clock = _Clock()
    loop = watchdog.WatchdogLoop(
        watchdog.WatchdogConfig(startup_timeout_s=None),
        metrics_path=tmp_path / "metrics.jsonl",
        alert_path=tmp_path / "ALERT.json",
        container_probe=container,
        checkpoints_root=root,
        on_checkpoint=hook,
        clock=clock,
        sleep=clock.sleep,
    )
    outcome = loop.run()
    assert outcome.status == "finished" and seen == [31, 46]
    assert outcome.summary["checkpoint_hook_errors"] == [
        "checkpoint hook failed for iter_0000046: RuntimeError: retention container failed"
    ]


def test_measure_throughput_skips_startup_and_spans_relaunches() -> None:
    first = [_train(step, 100.0 + 10.0 * step) for step in range(1, 21)]
    resumed = [_train(step, 1000.0 + 10.0 * (step - 10)) for step in range(11, 41)]
    measured = watchdog.measure_throughput(first + resumed, global_batch_size=128, skip_first=3)
    assert measured is not None and measured["attempts"] == 2
    # (20-4) + (40-14) steps over (160 + 260) s, 128 samples each.
    assert measured["measured_steps"] == 42 and measured["samples_per_s"] == pytest.approx(42 * 128 / 420.0)
    assert watchdog.measure_throughput(first[:4], global_batch_size=128) is None


# ---- training: launch contract additions


def test_required_markers_follow_the_armed_patches() -> None:
    assert training.required_markers({}) == training.ALWAYS_REQUIRED_MARKERS
    assert "[qsd] adam-step observable armed" in training.ALWAYS_REQUIRED_MARKERS
    armed = training.required_markers({"QSD_FLEX_DYNAMIC": "1", "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES": "1"})
    assert armed[-2:] == ("[qsd] flex-dynamic armed", "[qsd] ray-amd-visible-devices armed")
    problems, _ = training.scan_training_log(
        [line for line in _log_lines("fresh") if "flex-dynamic" not in line],
        kind="fresh",
        world_size=2,
        expect_completed=True,
        required=armed,
    )
    assert any("flex-dynamic" in p for p in problems)


def test_flex_dynamic_is_fixed_and_labels_name_the_stage(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, trainers=2, extractors=2)
    env = training.train_env(launch, training.effective_config(launch))
    assert env["QSD_FLEX_DYNAMIC"] == "1" and "QSD_FLEX_DYNAMIC" in training.RESERVED_ENV
    with pytest.raises(training.TrainLaunchError, match="QSD_FLEX_DYNAMIC"):
        training.train_env(
            dataclasses.replace(launch, extra_env=(("QSD_FLEX_DYNAMIC", "0"),)), training.effective_config(launch)
        )
    argv = training.build_train_argv(launch, training.effective_config(launch))
    labels = dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "--label")
    assert labels[training.LABEL_STAGE_DIR] == str(launch.stage_dir) and labels[training.LABEL_LINEAGE] == "L1"
    assert labels[training.LABEL_ATTEMPT] == "1" and "qsd.profile" not in labels


def test_a_resume_records_and_verifies_the_step_it_restarts_from(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, kind="resume", trainers=2, extractors=2)
    runner = FakeRunner()
    container = training.start_train_container(launch, runner=runner)
    assert container.resume_from == (51, 50)
    start = training.read_launch_records(launch.stage_dir)[-1]
    assert start["event"] == "start" and start["resume_from"] == [51, 50] and start["started_at"] > 0
    problems, _ = training.scan_training_log(
        _log_lines("resume"), kind="resume", world_size=2, expect_completed=True, expected_resume_step=50
    )
    assert problems == []
    problems, _ = training.scan_training_log(
        _log_lines("resume"), kind="resume", world_size=2, expect_completed=True, expected_resume_step=60
    )
    assert any("restarted from step 50" in p and "global_step 60" in p for p in problems)


def test_running_train_containers_and_attach_checks(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, trainers=2, extractors=2)
    stage_label = {training.LABEL_STAGE_DIR: str(launch.stage_dir)}

    def container(name: str, *, running: bool = True, **labels: str) -> dict[str, Any]:
        info = _container(name, running=running)
        info["Config"]["Labels"].update({**stage_label, **labels})
        return info

    ours = launch.container_name
    runner = FakeRunner(
        {
            ours: container(ours),
            "stopped": container("stopped", running=False),
            "foreign": container("foreign", **{"qsd.owner": "someone"}),
            "tool": container("tool", **{"qsd.role": "tool"}),
            "other-method": container("other-method", **{"qsd.method": "other"}),
        }
    )
    real = runner.__call__

    def with_ps(argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        if list(argv[:2]) == ["docker", "ps"]:
            return CommandResult(tuple(argv), 0, "\n".join(c["Id"] for c in runner.containers.values()) + "\n")
        return real(argv, timeout=timeout)

    found = training.running_train_containers("tester", "dflash2", runner=with_ps)
    assert [state.name for state in found] == [ours]
    state = found[0]
    assert training.container_identity(state) == IDENTITY
    record = {"event": "start", "container_id": state.id, "attempt": 1, "kind": "fresh", "utc": "2026-10-14T10:00:00Z"}
    attached = training.attach_train_container(launch, state, record)
    assert attached.attached and attached.kind == "fresh" and attached.started_at > 0
    with pytest.raises(training.TrainLaunchError, match="start record names"):
        training.attach_train_container(launch, state, {**record, "container_id": "someone-else"})
    with pytest.raises(training.TrainLaunchError, match="attempt 1 does not match"):
        training.attach_train_container(launch, state, {**record, "attempt": 2})
    elsewhere = dataclasses.replace(launch, stage_dir=tmp_path / "elsewhere")
    with pytest.raises(training.TrainLaunchError, match="runs stage"):
        training.attach_train_container(elsewhere, state, record)


def test_a_restarted_log_follower_keeps_the_partial_copy(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "train-01.log"
    log.parent.mkdir()
    log.write_text("partial\n")
    data = b"from the start\nall of it\n"
    follower = training.LogFollower("qsd-x", log, popen=lambda argv, **kw: _FakeProcess(data), restart=True)
    assert follower.start().join(timeout=10)
    assert log.read_bytes() == data and (tmp_path / "logs" / "train-01.log.attach1").read_text() == "partial\n"
    assert training.latest_train_log(tmp_path) == log  # the backup is not mistaken for an attempt log


def test_interrupted_saves_are_removed_through_the_tool_container(tmp_path: Path) -> None:
    launch = _stage_tree(tmp_path, kind="resume")
    root = launch.checkpoints_root
    _make_iter(root, 66, global_step=65, omit=("meta.json",))
    runner = FakeRunner()
    plan = training.discard_saves_after_tracker(
        launch.stage_dir, run_root=tmp_path / "run", identity=IDENTITY, image="img:tag", runner=runner
    )
    assert [a.iteration for a in plan.changes] == [66]
    (run,) = runner.ran("docker", "run")
    assert run[-3:] == ["-rf", "--", str(root / "iter_0000066")] and "--network=none" in run
    audit = [json.loads(line) for line in (launch.stage_dir / "logs" / "retention.jsonl").read_text().splitlines()]
    assert audit[-1]["iteration"] == 66 and "interrupted save" in audit[-1]["reason"]


# ---- adversarial-review regressions


def test_dflash2_component_terms_rebuild_the_optimized_objective(site: types.ModuleType) -> None:
    weights = site.objective_position_weights(4, "decay", 4.0)
    assert weights[:2] == [1.0, 1.0] and weights[2] == pytest.approx(math.exp(-0.25))
    assert site.objective_position_weights(4, "decay", None) == [1.0] * 4
    assert site.objective_position_weights(4, "dpace", 4.0) is None
    # Two supervised tokens at each of positions 1..3 (position 0 is the anchor): their CE and L1.
    ce = {1: [2.0, 4.0], 2: [3.0, 5.0], 3: [1.0, 1.0]}
    l1 = {1: [0.5, 0.7], 2: [0.9, 1.1], 3: [0.2, 0.4]}
    ce_alpha, l1_alpha, sel_alpha, selector = 0.1, 0.45, 1.0, 3.5
    numerator = (
        sum(weights[k] * (ce_alpha * c + l1_alpha * d) for k in ce for c, d in zip(ce[k], l1[k], strict=True))
        + sel_alpha * selector
    )
    denominator = sum(weights[k] * len(ce[k]) for k in ce)
    loss_per_position = [0.0] + [sum(ce[k]) / len(ce[k]) for k in (1, 2, 3)]
    count_per_position = [0.0] + [float(len(ce[k])) for k in (1, 2, 3)]
    kwargs = {"weights": weights, "ce_alpha": ce_alpha, "selector_alpha": sel_alpha}
    terms = site.dflash2_component_terms(
        loss_per_position, count_per_position, (numerator, denominator), selector, l1_alpha=l1_alpha, **kwargs
    )
    ce_term, l1_term = (terms[key][0] / terms[key][1] for key in ("ce_loss", "l1_loss"))
    assert ce_term == pytest.approx(sum(weights[k] * sum(ce[k]) for k in ce) / denominator)
    assert l1_term == pytest.approx(sum(weights[k] * sum(l1[k]) for k in l1) / denominator)
    # Pooled like the objective: the alpha-weighted terms plus the selector term are the optimized loss.
    total = ce_alpha * ce_term + l1_alpha * l1_term + sel_alpha * selector / denominator
    assert total == pytest.approx(numerator / denominator)
    # The recorded pure-CE decision (l1_loss_alpha=0) logs no L1 term at all.
    pure = site.dflash2_component_terms(
        loss_per_position, count_per_position, (numerator, denominator), selector, l1_alpha=0.0, **kwargs
    )
    assert set(pure) == {"ce_loss"}


def test_dflash2_launches_arm_the_ce_l1_observable(tmp_path: Path) -> None:
    assert ("QSD_DFLASH2_COMPONENTS", "[qsd] dflash2-components armed") in training.PATCH_MARKERS
    assert "QSD_DFLASH2_COMPONENTS" in training.RESERVED_ENV
    assert "[qsd] dflash2-components armed" in training.required_markers({"QSD_DFLASH2_COMPONENTS": "1"})
    dflash2 = _stage_tree(tmp_path / "a", trainers=2, extractors=2)
    assert training.train_env(dflash2, training.effective_config(dflash2))["QSD_DFLASH2_COMPONENTS"] == "1"
    dspark = dataclasses.replace(dflash2, identity=dataclasses.replace(dflash2.identity, method="dspark"))
    assert "QSD_DFLASH2_COMPONENTS" not in training.train_env(dspark, training.effective_config(dspark))


def test_the_chown_tool_container_is_labelled_and_networkless(tmp_path: Path) -> None:
    runner = FakeRunner()
    stage, cache = tmp_path / "lineages" / "x" / "stages" / "main", tmp_path / "torchspec_cache" / "trainers4"
    stage.mkdir(parents=True)
    cache.mkdir(parents=True)
    training.container_chowner(IDENTITY, "sha256:derived", runner=runner)([stage, cache, tmp_path / "missing"])
    (argv,) = [list(call) for call in runner.calls if list(call)[:2] == ["docker", "run"]]
    assert argv[argv.index("--entrypoint") + 1] == "chown" and "--network=none" in argv and "--rm" in argv
    assert argv[argv.index("--name") + 1] == IDENTITY.container_name("tool-chown")
    assert argv[-2:] == sorted([str(stage.resolve()), str(cache.resolve())])  # the missing path is skipped
    assert f"{os.getuid()}:{os.getgid()}" in argv and "--device=/dev/kfd" not in argv
