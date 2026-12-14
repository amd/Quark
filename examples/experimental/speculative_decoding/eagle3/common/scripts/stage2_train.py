#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Train the EAGLE-4 low-rank candidate head on cached target hidden states (run through ``stage2.sh``).

Only the two factors train. The drafter is frozen and runs under ``no_grad``; at every TTT depth the forward KL from the
dense head's softmax to the low-rank head's softmax is backpropagated into the factors, depth ``i`` weighted as in
stage 1. The factors start from a truncated SVD of the dense head, and held-out recall and shortlist-restricted
acceptance are reported against that start.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import candidate_head as ch
import stage2_common as common
import torch
import torch.distributed as dist

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def cosine_lr(step: int, total: int, warmup: int, peak: float, floor_ratio: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * (floor_ratio + (1 - floor_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


def evaluate(trainer, samples, up, down, args, depth_weights):
    hook = common.CandidateLossHook(
        up,
        down,
        ks=sorted({1, 8, args.num_candidates}),
        num_candidates=args.num_candidates,
        depth_weights=depth_weights,
    )
    common.install_hook(trainer, hook)
    with torch.no_grad():
        for start in range(0, len(samples), args.micro_batch):
            trainer._forward(common.collate(trainer, samples[start : start + args.micro_batch]))
    return common.acceptance_from_depths(common.per_depth_summary(hook))


def save(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--train-cache", nargs="+", required=True)
    parser.add_argument("--eval-cache", nargs="+", required=True)
    parser.add_argument("--out", required=True, help="output directory (inside the container)")
    parser.add_argument("--init", default="svd", help="'svd' or a factors file (.pt / export directory)")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--num-candidates", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--accum", type=int, default=8, help="samples per rank per optimizer step")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0: all epochs)")
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--stats-tokens", type=int, default=512, help="tokens per depth used for training-time recall")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args, overrides = parser.parse_known_args()

    trainer, _ = common.build_trainer(args.config, args.draft, *overrides)
    rank = dist.get_rank()
    train = common.load_cache(args.train_cache)
    heldout = common.load_cache(args.eval_cache)
    _, dense_weight, _ = trainer.draft_model.get_lm_head_params()
    dense_weight = dense_weight.detach()
    device = dense_weight.device
    depth_weights = tuple(trainer._ploss_weights)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.init == "svd":
        up, down = ch.svd_init(dense_weight, args.rank)
        common.broadcast_factors(up, down)
    else:
        up, down = (t.to(device) for t in common.load_factors(args.init))
    up, down = up.detach().clone().requires_grad_(True), down.detach().clone().requires_grad_(True)
    optimizer = torch.optim.AdamW([up, down], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    for p in (up, down):
        p.grad = torch.zeros_like(p)  # every rank must hold a gradient to all-reduce even if a batch had no tokens

    # load_cache shards by rank, so shard sizes can differ by one. Every optimizer step all-reduces the gradients, so all
    # ranks must take the same number of steps: use the smallest shard's step count. A larger shard leaves its tail
    # (fewer than ``accum`` samples, plus any whole extra steps) unused in an epoch; the per-epoch shuffle changes which
    # samples those are.
    shard_steps = torch.tensor(len(train) // args.accum, device=device)
    dist.all_reduce(shard_steps, op=dist.ReduceOp.MIN)
    steps_per_epoch = max(int(shard_steps), 1)
    if rank == 0:
        logger.info(
            f"{steps_per_epoch} steps per epoch ({len(train) - steps_per_epoch * args.accum} unused samples on rank 0)"
        )
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    step, best = 0, -1.0
    last_path, best_path = out / "last.pt", out / "best.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        with torch.no_grad():
            up.copy_(state["up"])
            down.copy_(state["down"])
        optimizer.load_state_dict(state["optimizer"])
        step, best = state["step"], state["best"]
        if rank == 0:
            logger.info(f"resumed from step {step}")

    def log(record: dict) -> None:
        if rank == 0:
            with (out / "log.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            logger.info(json.dumps(record))

    if step == 0:
        baseline = evaluate(trainer, heldout, up.detach(), down.detach(), args, depth_weights)
        log({"event": "baseline", "step": 0, **baseline})
        best = baseline["simulated_acc_len_restricted"]
        if rank == 0:
            save(best_path, up=up.detach().cpu(), down=down.detach().cpu(), step=0, metrics=baseline)

    hook = common.CandidateLossHook(
        up,
        down,
        ks=[1, 8, args.num_candidates],
        num_candidates=args.num_candidates,
        depth_weights=depth_weights,
        train=True,
        stats_tokens=args.stats_tokens,
        accumulation=args.accum,
    )
    started = time.time()
    while step < total:
        epoch, within = divmod(step, steps_per_epoch)
        order = list(range(len(train)))
        random.Random(args.seed * 1000 + epoch * 7 + rank).shuffle(order)
        hook.reset()
        common.install_hook(trainer, hook)
        for index in order[within * args.accum : (within + 1) * args.accum]:
            with torch.no_grad():
                trainer._forward(common.collate(trainer, [train[index]]))
        for p in (up, down):
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        norm = float(torch.nn.utils.clip_grad_norm_([up, down], args.max_grad_norm))
        lr = cosine_lr(step, total, args.warmup, args.lr, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        for p in (up, down):
            p.grad.zero_()
        step += 1
        if step % args.log_every == 0 or step == total:
            depths = common.per_depth_summary(hook, reduce=True)
            kl = torch.tensor(hook.kl_sum / args.accum, device=device)
            dist.all_reduce(kl, op=dist.ReduceOp.AVG)
            log(
                {
                    "event": "train",
                    "step": step,
                    "epoch": round(step / steps_per_epoch, 3),
                    "lr": lr,
                    "grad_norm": norm,
                    "kl_per_token_per_depth_sum": float(kl),
                    "elapsed_s": round(time.time() - started, 1),
                    **{
                        k: v
                        for k, v in common.acceptance_from_depths(depths).items()
                        if k.startswith(("mean_recall@", "simulated"))
                    },
                }
            )
        if step % args.eval_every == 0 or step == total:
            metrics = evaluate(trainer, heldout, up.detach(), down.detach(), args, depth_weights)
            log({"event": "eval", "step": step, **metrics})
            if metrics["simulated_acc_len_restricted"] > best and rank == 0:
                best = metrics["simulated_acc_len_restricted"]
                save(best_path, up=up.detach().cpu(), down=down.detach().cpu(), step=step, metrics=metrics)
            best_t = torch.tensor(best, device=device, dtype=torch.float64)
            dist.broadcast(best_t, src=0)
            best = float(best_t)
        if rank == 0 and (step % args.save_every == 0 or step == total):
            save(last_path, up=up.detach(), down=down.detach(), optimizer=optimizer.state_dict(), step=step, best=best)
        dist.barrier()
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
