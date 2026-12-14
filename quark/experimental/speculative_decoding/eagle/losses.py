#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Training-time-test (TTT) losses for EAGLE-3/4: hard-label cross-entropy and soft-target forward KL.

The draft is trained to predict the next ``ttt_length`` tokens. Later positions
in the unroll are harder and noisier, so their contribution is down-weighted by
``position_decay`` (position-decay weighting). We also report a simulated
acceptance length (``sim_acc_len``) as a cheap in-training proxy -- but note it
systematically *overestimates* real served AL, which is exactly why serve-eval
in the loop (not this metric) gates checkpoint selection.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ttt_loss(
    step_logits: list[torch.Tensor],
    step_targets: list[torch.Tensor],
    loss_mask: torch.Tensor | list[torch.Tensor],
    position_decay: float = 0.8,
) -> dict[str, torch.Tensor]:
    """Weighted cross-entropy over a TTT unroll.

    Args:
        step_logits:  list (len = unroll depth) of draft logits ``[B, T, Vdraft]``.
        step_targets: list of target token ids ``[B, T]`` (already mapped to the
                      draft vocab; ``-100`` marks ignored/OOV positions).
        loss_mask:    ``[B, T]`` float mask (1 = supervised position), shared by every depth, or one
                      such mask per depth.
        position_decay: per-step weight decay across the unroll.

    Returns a dict with ``loss`` (scalar), ``sim_acc_len`` and per-step
    ``acc@k`` top-1 accuracies for logging.
    """
    total_loss = step_logits[0].new_zeros(())
    weight_sum = 0.0
    per_step_acc: list[torch.Tensor] = []

    for k, (logits, targets) in enumerate(zip(step_logits, step_targets, strict=False)):
        mask = (loss_mask[k] if isinstance(loss_mask, list) else loss_mask).bool()
        w = position_decay**k
        v = logits.shape[-1]
        ce = F.cross_entropy(
            logits.reshape(-1, v),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(targets.shape)
        step_mask = mask & (targets != -100)
        denom = step_mask.sum().clamp_min(1)
        step_loss = (ce * step_mask).sum() / denom
        total_loss = total_loss + w * step_loss
        weight_sum += w

        with torch.no_grad():
            pred = logits.argmax(-1)
            correct = ((pred == targets) & step_mask).sum().float()
            per_step_acc.append(correct / denom)

    return _finalize(total_loss / max(weight_sum, 1e-8), per_step_acc, step_logits[0])


def _finalize(loss: torch.Tensor, per_step_acc: list[torch.Tensor], like: torch.Tensor) -> dict[str, torch.Tensor]:
    """Package the weighted loss with ``sim_acc_len`` and the per-step ``acc@k`` metrics."""
    # sim_acc_len: expected run length if we accept while consecutive top-1 hits.
    with torch.no_grad():
        acc = torch.stack(per_step_acc) if per_step_acc else like.new_zeros(1)
        sim_acc_len = torch.ones((), device=acc.device)
        running = torch.ones((), device=acc.device)
        for a in acc:
            running = running * a
            sim_acc_len = sim_acc_len + running

    out: dict[str, torch.Tensor] = {"loss": loss, "sim_acc_len": sim_acc_len}
    for k, a in enumerate(per_step_acc):
        out[f"acc@{k}"] = a
    return out


def ttt_forward_kl_loss(
    step_logits: list[torch.Tensor],
    step_target_logits: list[torch.Tensor],
    loss_mask: torch.Tensor | list[torch.Tensor],
    position_decay: float = 0.8,
    draft_to_target_ids: torch.Tensor | None = None,
    target_to_draft_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Soft-target TTT loss, as in EAGLE-4 / TorchSpec ``loss_type="forward_kl"``.

    Each supervised position is scored against the target model's whole next-token distribution
    ``p = softmax(target_logits)`` instead of one ground-truth token:
    ``logsumexp(draft) - sum(p * draft)``. This is the forward KL ``KL(p || q)`` up to the constant
    entropy of ``p`` (the same quantity TorchSpec reports), so gradients are identical.

    Args:
        step_logits:        per-depth draft logits ``[B, T_k, Vdraft]``.
        step_target_logits: per-depth target logits ``[B, T_k, Vtarget]``, aligned with the draft slot by
                            slot: slot ``j`` holds the target's prediction for the token the draft
                            predicts there. ``T_k`` may shrink with depth (slots past the end of the
                            sequence have no target); pass views, not copies.
        loss_mask:          ``[B, T]`` supervision mask (1 = supervised) shared by every depth (its first
                            ``T_k`` slots are used), or one ``[B, T_k]`` mask per depth.
        position_decay:     per-depth weight decay across the unroll.
        draft_to_target_ids: ``[Vdraft]`` target id of each draft-vocab row, when the draft vocabulary
                            is compressed. The target distribution is then restricted to those ids and
                            renormalized, and positions whose target top-1 lies outside the draft
                            vocabulary are not supervised (``target_to_draft_mask`` is the bool
                            ``[Vtarget]`` membership mask).

    Returns the same dict as :func:`ttt_loss`. ``acc@k`` is the agreement of the draft's top-1 with the
    target's top-1.
    """
    total_loss = step_logits[0].new_zeros(())
    weight_sum = 0.0
    per_step_acc: list[torch.Tensor] = []

    for k, (logits, target_logits) in enumerate(zip(step_logits, step_target_logits, strict=True)):
        w = position_decay**k
        step_mask = (loss_mask[k] if isinstance(loss_mask, list) else loss_mask).bool()[:, : logits.shape[1]]
        if target_to_draft_mask is not None:
            step_mask = step_mask & target_to_draft_mask[target_logits.argmax(-1)]
        # Select supervised rows first: the softmax below is over the full vocabulary.
        rows = step_mask.reshape(-1).nonzero(as_tuple=True)[0]
        denom = max(int(rows.numel()), 1)
        if rows.numel() == 0:
            # Keep the graph connected so every parameter still gets a (zero) gradient.
            total_loss = total_loss + w * logits.sum() * 0.0
            per_step_acc.append(logits.new_zeros(()).detach())
            weight_sum += w
            continue

        draft = logits.reshape(-1, logits.shape[-1]).index_select(0, rows).float()
        target = target_logits.reshape(-1, target_logits.shape[-1]).index_select(0, rows).float()
        if draft_to_target_ids is not None:
            target = target.index_select(-1, draft_to_target_ids)
        p = torch.softmax(target, dim=-1)
        step_loss = (torch.logsumexp(draft, dim=-1) - (p * draft).sum(-1)).sum() / denom
        total_loss = total_loss + w * step_loss
        weight_sum += w

        with torch.no_grad():
            per_step_acc.append((draft.argmax(-1) == target.argmax(-1)).float().sum() / denom)

    return _finalize(total_loss / max(weight_sum, 1e-8), per_step_acc, step_logits[0])
