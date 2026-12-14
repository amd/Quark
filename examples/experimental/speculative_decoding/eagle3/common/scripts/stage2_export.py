#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Write the EAGLE-4 stage-2 export: the stage-1 draft plus the trained candidate head (run through ``stage2.sh``).

The output directory holds ``config.json`` and ``model.safetensors``. Every stage-1 tensor is copied unchanged, the two
factors are added in bf16 under the names the EAGLE-4 harness loads, and ``efficient_lm_head_config`` is added to the
config. The result is read back and checked against the harness's export contract before the tool reports success.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import candidate_head as ch
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _header(path: Path) -> dict[str, tuple[tuple[int, ...], str]]:
    import struct

    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size))
    return {name: (tuple(entry["shape"]), entry["dtype"]) for name, entry in header.items() if name != "__metadata__"}


def _load(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(str(path), "pt") as handle:
        return {name: handle.get_tensor(name) for name in handle.keys()}, dict(handle.metadata() or {})  # noqa: SIM118


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dense", type=Path, required=True, help="stage-1 export directory")
    parser.add_argument(
        "--factors", type=Path, required=True, help="trained factors: best.pt / last.pt of stage2_train"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-candidates", type=int, default=128)
    args = parser.parse_args()

    # Launched through stage2.sh, which starts one process per GPU: only rank 0 writes the export.
    if int(os.environ.get("RANK", "0")) != 0:
        return 0
    if (args.out / "model.safetensors").exists():
        raise SystemExit(f"{args.out} already holds an export; choose a new directory")
    dense, metadata = _load(args.dense / "model.safetensors")
    dense_config = json.loads((args.dense / "config.json").read_text(encoding="utf-8"))
    state = torch.load(args.factors, map_location="cpu")
    up, down = state["up"].float(), state["down"].float()
    rank = int(down.shape[0])
    if tuple(up.shape) != (dense_config["vocab_size"], rank) or down.shape[1] != dense_config["hidden_size"]:
        raise SystemExit(f"factors {tuple(up.shape)}/{tuple(down.shape)} do not fit vocab/hidden of {args.dense}")

    tensors = ch.stage2_tensors(dense, up, down)
    config = ch.stage2_config(dense_config, rank, args.num_candidates)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "model.safetensors"), metadata=metadata)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    problems = ch.contract_problems(
        _header(args.out / "model.safetensors"), json.loads((args.out / "config.json").read_text())
    )
    written, _ = _load(args.out / "model.safetensors")
    problems += ch.identical_outside_head(dense, written)
    if not torch.equal(written[ch.HEAD_WEIGHT], up.to(torch.bfloat16)) or not torch.equal(
        written[ch.DOWN_WEIGHT], down.to(torch.bfloat16)
    ):
        problems.append("the written factors differ from the trained ones")
    if problems:
        raise SystemExit("export verification failed:\n  " + "\n  ".join(problems))
    print(
        json.dumps(
            {
                "out": str(args.out),
                "rank": rank,
                "num_candidates": args.num_candidates,
                "tensors": len(tensors),
                "trained_step": state.get("step"),
                "metrics": state.get("metrics"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
