#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Prepare a run that only fills TorchSpec's eval cache with target hidden states for EAGLE-4 stage-2 training.

TorchSpec caches the target's hidden states for its eval set through the same extraction path training uses. Pointing
``dataset.eval_data_path`` at a larger prompt file and running one optimizer step therefore leaves the cache behind,
under a key derived from that path, so it never collides with the stage-1 held-out cache.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

#: The overrides, as (key, value). Each key must appear in the stage-1 config; the first occurrence is replaced.
_FIXED = (
    ("eval_interval", "100000"),
    ("num_train_steps", "1"),
    ("save_interval", "100000"),
    ("save_per_epoch", "false"),
    ("training_num_gpus_per_node", "{train_gpus}"),
    ("inference_num_gpus", "{infer_gpus}"),
    ("inference_num_gpus_per_node", "{gpus}"),
)


def sample_rows(source: Path, count: int, seed: int) -> list[str]:
    """``count`` random non-empty lines of a JSONL file, in a fixed order for a given seed."""
    # Split on "\n" only: str.splitlines() also breaks at \u2028, \x0c and friends, which occur inside JSON strings.
    with source.open(encoding="utf-8", newline="\n") as handle:
        rows = [line if line.endswith("\n") else line + "\n" for line in handle if line.strip()]
    if count > len(rows):
        raise ValueError(f"asked for {count} rows but {source} has {len(rows)}")
    random.Random(seed).shuffle(rows)
    return rows[:count]


def _set(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^(\s*){re.escape(key)}:.*$")
    if not pattern.search(text):
        raise KeyError(
            f"the stage-1 config has no {key!r}; it is not a TorchSpec training config this tool understands"
        )
    return pattern.sub(lambda m: f"{m.group(1)}{key}: {value}", text, count=1)


def derive_config(
    stage1_config: str, *, prompts: str, cache_dir: str, output_dir: str, train_gpus: int = 2, infer_gpus: int = 2
) -> str:
    """The stage-1 training config with the settings that turn it into a cache-filling run."""
    text = _set(stage1_config, "eval_data_path", prompts)
    text = _set(text, "cache_dir", cache_dir)
    text = _set(text, "output_dir", output_dir)
    for key, value in _FIXED:
        text = _set(text, key, value.format(train_gpus=train_gpus, infer_gpus=infer_gpus, gpus=train_gpus + infer_gpus))
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage1-config", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="JSONL of rows to cache (stage-1 training rows)")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--work-dir", type=Path, required=True, help="host directory the run writes into")
    parser.add_argument(
        "--container-dir",
        help="the work directory as the container sees it (default: its own absolute path, which the launchers mount "
        "at the same path)",
    )
    parser.add_argument("--name", required=True, help="names the prompt file and the config")
    parser.add_argument("--train-gpus", type=int, default=2)
    parser.add_argument("--infer-gpus", type=int, default=2)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    container_dir = args.container_dir or str(args.work_dir.absolute())  # not resolve(): the mount keeps symlinks
    prompts = args.work_dir / f"prompts_{args.name}.jsonl"
    prompts.write_text("".join(sample_rows(args.source, args.count, args.seed)), encoding="utf-8")
    config = derive_config(
        args.stage1_config.read_text(encoding="utf-8"),
        prompts=f"{container_dir}/{prompts.name}",
        cache_dir=f"{container_dir}/cache",
        output_dir=f"{container_dir}/cachegen_{args.name}",
        train_gpus=args.train_gpus,
        infer_gpus=args.infer_gpus,
    )
    (args.work_dir / f"cachegen_{args.name}.yaml").write_text(config, encoding="utf-8")
    print(f"{container_dir}/cachegen_{args.name}.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
