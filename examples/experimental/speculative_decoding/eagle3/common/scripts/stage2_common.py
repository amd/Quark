# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""TorchSpec glue for EAGLE-4 stage 2: a frozen drafter, cached target hidden states and a candidate-head loss hook.

Runs under ``torchrun`` inside the runner image (see ``stage2.sh``). The drafter is built, loaded and fed through
TorchSpec's own ``Eagle3Trainer`` and ``Eagle3Model``, so the TTT unroll, loss masks and shifting are exactly those of
stage 1. Only the per-depth loss is replaced, through an instance override of ``Eagle3Model._calculate_loss``.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import candidate_head as ch
import torch
import torch.distributed as dist
import torch.nn.functional as F


def build_trainer(config_path: str, draft_path: str, *overrides: str) -> tuple[Any, Any]:
    """An ``Eagle3Trainer`` with the stage-1 draft loaded, to be run under ``no_grad``; returns ``(trainer, args)``.

    ``config_path`` is the training config of the stage-1 run. ``draft_path`` is a stage-1 export (a directory with
    ``model.safetensors``, with no candidate head in it).
    """
    sys.argv = [sys.argv[0], "--config", config_path, f"model.initial_draft_model_path={draft_path}", *overrides]
    from torchspec.data.utils import DataCollatorWithPadding
    from torchspec.models.draft.auto import AutoDraftModelConfig
    from torchspec.train_entry import parse_config
    from torchspec.training.eagle3_trainer import Eagle3Trainer
    from torchspec.utils.distributed import init_gloo_group

    args = parse_config()
    args.lr_total_steps = 1000  # the optimizer TorchSpec builds is never stepped
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    init_gloo_group()
    args.rank, args.world_size = dist.get_rank(), dist.get_world_size()
    config = AutoDraftModelConfig.from_file(args.draft_model_config)
    trainer = Eagle3Trainer(args)
    trainer.init_model(draft_model_config=config, target_model_path=args.target_model_path)
    trainer._eval_collator = DataCollatorWithPadding(usp_enabled=False)
    # The drafter is frozen by never being stepped and always run under no_grad, not by requires_grad=False:
    # TorchSpec's gradient-sync wrapper refuses a module without trainable parameters at its first forward.
    trainer.eagle3.eval()
    return trainer, args


def load_cache(directories: Sequence[str]) -> list[dict[str, Any]]:
    """This rank's share of the cached samples in one or more eval-cache directories.

    A cache holds one ``eval_rank_<n>.pt`` per rank of the run that wrote it, which need not match this run's world
    size, so every file is memory-mapped and rank ``r`` of ``w`` takes the samples whose global index is ``r`` modulo ``w``.
    """
    samples: list[dict[str, Any]] = []
    for directory in directories:
        files = sorted(Path(directory).glob("eval_rank_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        if not files:
            raise FileNotFoundError(f"no eval_rank_*.pt files in {directory}")
        for path in files:
            samples.extend(torch.load(path, weights_only=False, mmap=True))
    return samples[dist.get_rank() :: dist.get_world_size()]


def collate(trainer: Any, chunk: Sequence[dict[str, Any]]) -> dict[str, Any]:
    batch = trainer._eval_collator(list(chunk))
    return {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def broadcast_factors(up: torch.Tensor, down: torch.Tensor) -> None:
    """Make every rank hold rank 0's factors (an SVD is deterministic, but this removes any doubt)."""
    dist.broadcast(up, src=0)
    dist.broadcast(down, src=0)


def load_factors(path: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Factors from a stage-2 export directory (``model.safetensors``) or a trainer checkpoint (``.pt``)."""
    target = Path(path)
    if target.suffix == ".pt":
        state = torch.load(target, map_location="cpu")
        return state["up"].float(), state["down"].float()
    from safetensors import safe_open

    with safe_open(str(target / "model.safetensors" if target.is_dir() else target), "pt") as handle:
        return handle.get_tensor(ch.HEAD_WEIGHT).float(), handle.get_tensor(ch.DOWN_WEIGHT).float()


class CandidateLossHook:
    """Replacement for ``Eagle3Model._calculate_loss`` that scores or trains the candidate head at each TTT depth.

    ``train=False`` only gathers :func:`candidate_head.candidate_stats` per depth (including the dense and the
    shortlist-restricted agreement with the target model's token). ``train=True`` backpropagates the forward KL of
    each depth straight into the factors, depth ``i`` weighted like stage 1 (``ploss_weights``), and gathers the same
    statistics on at most ``stats_tokens`` tokens per call.
    """

    def __init__(
        self,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        ks: Sequence[int],
        num_candidates: int,
        depth_weights: Sequence[float] = (),
        train: bool = False,
        stats_tokens: int = 0,
        accumulation: int = 1,
        token_chunk: int = 1024,
    ) -> None:
        self.up, self.down = up, down
        self.ks, self.num_candidates = tuple(ks), num_candidates
        self.depth_weights = tuple(depth_weights)
        self.train, self.stats_tokens = train, stats_tokens
        self.accumulation, self.token_chunk = accumulation, token_chunk
        self.stats: dict[int, list[dict[str, float]]] = defaultdict(list)
        self.kl_sum = 0.0

    def reset(self) -> None:
        self.stats = defaultdict(list)
        self.kl_sum = 0.0

    def __call__(
        self,
        *,
        hidden_states: torch.Tensor,
        target: Any,
        mask: torch.Tensor,
        idx: int,
        seq_length: int,
        norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        norm_eps: float,
        lm_head_up: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zero = hidden_states.new_zeros((), dtype=torch.float32)
        valid = mask.flatten().nonzero().squeeze(-1)
        if valid.numel() == 0:
            return zero, zero, zero, zero
        width = hidden_states.shape[-1]
        with torch.no_grad():
            h = ch.rms_norm(hidden_states.reshape(-1, width).index_select(0, valid), norm_weight, norm_eps)
            ths = target.hidden_states_padded[:, idx : idx + seq_length].reshape(-1, width).index_select(0, valid)
            tokens = F.linear(ths, target.lm_head_weight).argmax(-1)
        if self.train:
            weight = self.depth_weights[idx] / sum(self.depth_weights) / self.accumulation
            with torch.enable_grad():
                kl = ch.candidate_kl_sum(h, lm_head_weight, self.up, self.down, token_chunk=self.token_chunk)
                (weight * kl / h.shape[0]).backward()
            self.kl_sum += float(kl.detach()) / h.shape[0]
        limit = self.stats_tokens if self.train else h.shape[0]
        if limit:
            self.stats[idx].append(
                ch.candidate_stats(
                    h[:limit],
                    lm_head_weight,
                    self.up.detach(),
                    self.down.detach(),
                    ks=self.ks,
                    num_candidates=self.num_candidates,
                    target_tokens=tokens[:limit],
                    token_chunk=self.token_chunk,
                )
            )
        return zero, zero, zero, zero


def install_hook(trainer: Any, hook: CandidateLossHook) -> None:
    trainer.eagle3._calculate_loss = hook


def per_depth_summary(hook: CandidateLossHook, *, reduce: bool = True) -> list[dict[str, float]]:
    """Per-depth mean statistics, summed across ranks first when ``reduce``."""
    depths = sorted(hook.stats)
    keys = sorted(ch.merge_stats(hook.stats[depths[0]])) if depths else []
    summary = []
    for depth in range(max(depths) + 1 if depths else 0):
        merged = ch.merge_stats(hook.stats.get(depth, [])) or dict.fromkeys(keys, 0.0)
        if reduce and dist.is_initialized():
            names = sorted(merged)
            vector = torch.tensor([merged[name] for name in names], dtype=torch.float64, device="cuda")
            dist.all_reduce(vector)
            merged = dict(zip(names, vector.tolist(), strict=True))
        summary.append(ch.summarize_stats(merged))
    return summary


def acceptance_from_depths(summary: Sequence[dict[str, float]]) -> dict[str, float]:
    """Shortlist-restricted and dense ``simulated_acc_len`` over the TTT depths, plus the overall token-weighted recall."""
    total = sum(depth["count"] for depth in summary) or 1.0
    result = {
        "simulated_acc_len_restricted": ch.simulated_acceptance([d["restricted_match"] for d in summary]),
        "simulated_acc_len_dense": ch.simulated_acceptance([d["dense_match"] for d in summary]),
    }
    for key in summary[0] if summary else ():
        if key.startswith(("recall@", "mass@")) or key in ("kl", "restricted_match", "dense_match"):
            result[f"mean_{key}"] = sum(d[key] * d["count"] for d in summary) / total
    return result
