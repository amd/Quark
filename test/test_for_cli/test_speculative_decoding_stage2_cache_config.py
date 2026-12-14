#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""EAGLE-4 stage 2: preparing the run that caches target hidden states for training the candidate head."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "experimental"
    / "speculative_decoding"
    / "eagle3"
    / "common"
    / "scripts"
    / "stage2_cache_config.py"
)
spec = importlib.util.spec_from_file_location("stage2_cache_config", SCRIPT)
assert spec is not None and spec.loader is not None
cfg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cfg)

STAGE1 = """\
dataset:
  eval_data_path: data/onpolicy_eval.jsonl
  eval_interval: 500
training:
  num_train_steps: null
  save_interval: 5000
  save_per_epoch: true
  training_num_gpus_per_node: 4
inference:
  inference_num_gpus: 4
  inference_num_gpus_per_node: 8
cache_dir: cache
output_dir: training
"""


def test_rows_with_unicode_line_separators_stay_whole(tmp_path: Path) -> None:
    # json.dumps(ensure_ascii=False) leaves these characters in the line; splitlines() would cut the row in two.
    rows = [json.dumps({"text": f"row {i} with\x0cbreaks\x1cinside"}, ensure_ascii=False) for i in range(20)]
    source = tmp_path / "rows.jsonl"
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    picked = cfg.sample_rows(source, 20, seed=3)
    assert len(picked) == 20
    assert sorted(json.loads(line)["text"] for line in picked) == sorted(json.loads(r)["text"] for r in rows)


def test_sampling_is_reproducible_and_bounded(tmp_path: Path) -> None:
    source = tmp_path / "rows.jsonl"
    source.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(50)), encoding="utf-8")
    first = cfg.sample_rows(source, 10, seed=1)
    assert first == cfg.sample_rows(source, 10, seed=1) and first != cfg.sample_rows(source, 10, seed=2)
    assert len(set(first)) == 10
    with pytest.raises(ValueError, match="has 50"):
        cfg.sample_rows(source, 51, seed=1)


def test_derived_config_only_changes_the_cache_settings() -> None:
    derived = yaml.safe_load(
        cfg.derive_config(
            STAGE1,
            prompts="stage2/p.jsonl",
            cache_dir="stage2/cache",
            output_dir="stage2/out",
        )
    )
    assert derived["dataset"] == {"eval_data_path": "stage2/p.jsonl", "eval_interval": 100000}
    assert derived["training"]["num_train_steps"] == 1 and derived["training"]["save_per_epoch"] is False
    assert derived["training"]["save_interval"] == 100000 and derived["training"]["training_num_gpus_per_node"] == 2
    assert derived["inference"] == {"inference_num_gpus": 2, "inference_num_gpus_per_node": 4}
    assert derived["cache_dir"] == "stage2/cache" and derived["output_dir"] == "stage2/out"


def test_a_config_without_the_expected_keys_is_refused() -> None:
    with pytest.raises(KeyError, match="eval_data_path"):
        cfg.derive_config("cache_dir: x\n", prompts="p", cache_dir="c", output_dir="o")


SCRIPTS = SCRIPT.parent
TOOLS = ("candidate_head.py", "stage2_common.py", "stage2_eval.py", "stage2_train.py", "stage2_export.py")


def test_the_stage2_tools_ship_and_compile() -> None:
    for name in (*TOOLS, "stage2_cache_config.py", "stage2.sh", "stage2_cache.sh"):
        assert (SCRIPTS / name).is_file(), name
    for name in (*TOOLS, "stage2_cache_config.py"):
        compile((SCRIPTS / name).read_text(encoding="utf-8"), name, "exec")


def _run_launcher(tmp_path: Path, tool: str, **env: str) -> tuple[int, str, str]:
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    log = tmp_path / "docker.log"
    docker = bin_dir / "docker"
    docker.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{log}"\n', encoding="utf-8")
    docker.chmod(0o755)
    base = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "EX_DIR": str(tmp_path / "run"),
        "CACHE_DIR": str(tmp_path / "cache"),
    }
    result = subprocess.run(
        ["bash", str(SCRIPTS / "stage2.sh"), tool, "--flag", "value"],
        env={**base, **env},
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stderr, log.read_text(encoding="utf-8") if log.exists() else ""


def test_launcher_defaults_to_four_gpus_and_runs_the_tool_under_torchrun(tmp_path: Path) -> None:
    code, err, docker = _run_launcher(tmp_path, "stage2_eval.py")
    assert code == 0, err
    assert "HIP_VISIBLE_DEVICES=0,1,2,3" in docker and "--nproc_per_node=4" in docker
    # Every directory is mounted at its host path, so the container needs no fixed mount points.
    assets, run, torchspec = SCRIPTS.parent, tmp_path / "run", tmp_path / "cache" / "TorchSpec"
    assert f"{assets}:{assets}:ro" in docker and f"{assets}/scripts/stage2_eval.py --flag value" in docker
    assert f"{run}:{run}" in docker and f"{torchspec}:{torchspec}:ro" in docker and f"-w {run}" in docker


def test_launcher_refuses_more_than_four_gpus_and_unknown_tools(tmp_path: Path) -> None:
    code, err, docker = _run_launcher(tmp_path, "stage2_eval.py", GPUS="0,1,2,3,4")
    assert code != 0 and "at most 4 GPUs" in err and docker == ""
    code, err, docker = _run_launcher(tmp_path / "other", "nope.py")
    assert code != 0 and "no such tool" in err and docker == ""


def test_launcher_passes_extra_mounts(tmp_path: Path) -> None:
    code, err, docker = _run_launcher(tmp_path, "stage2_export.py", GPUS="0", STAGE2_MOUNT="/a:/x:ro /b:/y")
    assert code == 0, err
    assert "-v /a:/x:ro" in docker and "-v /b:/y" in docker and "--nproc_per_node=1" in docker
