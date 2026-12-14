#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Score a candidate head on cached held-out target hidden states (run through ``stage2.sh``).

Reports, per TTT depth and overall: recall@k of the dense head's top-1 token among the k best candidate scores
(ties against), the dense head's probability mass inside the shortlist, the KL from the dense head's softmax, and the
acceptance the draft would get from the shortlist (argmax of exact logits over the shortlist equals the target
model's token) next to the dense draft's own, as TorchSpec's ``simulated_acc_len``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import candidate_head as ch
import stage2_common as common
import torch
import torch.distributed as dist


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="training config of the stage-1 run (inside the container)")
    parser.add_argument("--draft", required=True, help="stage-1 export directory without a candidate head")
    parser.add_argument("--cache", nargs="+", required=True, help="eval-cache directories to score")
    parser.add_argument("--head", default="svd", help="'svd', or a stage-2 export directory / .pt checkpoint")
    parser.add_argument("--rank", type=int, default=128, help="rank for --head svd")
    parser.add_argument("--num-candidates", type=int, default=128)
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 8, 128, 256, 512])
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--out", default=None, help="write the JSON result here (rank 0)")
    args, overrides = parser.parse_known_args()

    trainer, _ = common.build_trainer(args.config, args.draft, *overrides)
    samples = common.load_cache(args.cache)
    _, dense_weight, _ = trainer.draft_model.get_lm_head_params()
    device = dense_weight.device
    if args.head == "svd":
        up, down = ch.svd_init(dense_weight.detach(), args.rank)
        common.broadcast_factors(up, down)
        retention = ch.energy_retention(dense_weight.detach(), up, down)
    else:
        up, down = (t.to(device) for t in common.load_factors(args.head))
        retention = None
    ks = sorted(set(args.ks) | {args.num_candidates})
    hook = common.CandidateLossHook(up, down, ks=ks, num_candidates=args.num_candidates)
    common.install_hook(trainer, hook)

    with torch.no_grad():
        for start in range(0, len(samples), args.micro_batch):
            trainer._forward(common.collate(trainer, samples[start : start + args.micro_batch]))
    depths = common.per_depth_summary(hook)
    result = {
        "head": args.head,
        "rank": int(down.shape[0]),
        "num_candidates": args.num_candidates,
        "energy_retention": retention,
        "samples_per_rank": len(samples),
        "world_size": dist.get_world_size(),
        "overall": common.acceptance_from_depths(depths),
        "per_depth": depths,
    }
    if dist.get_rank() == 0:
        text = json.dumps(result, indent=2)
        print("RESULT " + json.dumps({"head": args.head, **result["overall"]}))
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
