#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""EAGLE-4 stage 2: the low-rank candidate head ``A(Bh)`` that shortlists tokens for the dense ``lm_head``.

Serving scores the whole vocabulary with ``A (V x r)`` and ``B (r x H)``, keeps the ``K`` best tokens and rescores
only those with the unchanged dense head, so the head only has to put the right tokens on the shortlist. Training
distills the dense head's softmax into the factors with a forward KL (which weights each token by the dense head's
probability), starting from a truncated SVD of the dense head, with the rest of the drafter frozen.

Pure torch with no TorchSpec import, so it runs on CPU in tests and is shared by the trainer, the evaluator and the
exporter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HEAD_WEIGHT = "efficient_lm_head.weight"  # A: [V, r]
DOWN_WEIGHT = "efficient_lm_head_down_proj.weight"  # B: [r, H]
DENSE_WEIGHT = "lm_head.weight"  # W: [V, H]
HEAD_CONFIG_KEYS = frozenset({"type", "rank", "num_candidates"})


# --------------------------------------------------------------------------- initialisation


def _eigh(gram: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh`` that also works on a CPU tensor when this torch build has no CPU LAPACK (ROCm builds)."""
    try:
        return torch.linalg.eigh(gram)
    except RuntimeError as error:
        if "LAPACK" not in str(error) or gram.is_cuda or not torch.cuda.is_available():
            raise
        values, vectors = torch.linalg.eigh(gram.cuda())
        return values.to(gram.device), vectors.to(gram.device)


@torch.no_grad()
def svd_init(weight: torch.Tensor, rank: int, *, chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncated SVD of ``weight [V, H]`` as ``(A [V, r], B [r, H])`` with ``A @ B`` the best rank-``r`` fit.

    The right singular vectors come from the fp64 Gram matrix ``W^T W`` accumulated over vocabulary chunks, so the
    full matrix is never decomposed at once and the result does not depend on the chunk size beyond rounding. Each
    singular vector's sign is fixed (largest component positive) so repeated runs agree.
    """
    vocab, hidden = weight.shape
    if not 0 < rank <= min(vocab, hidden):
        raise ValueError(f"rank must be in [1, {min(vocab, hidden)}], got {rank}")
    gram = torch.zeros(hidden, hidden, dtype=torch.float64, device=weight.device)
    for start in range(0, vocab, chunk):
        part = weight[start : start + chunk].double()
        gram += part.T @ part
    eigenvalues, eigenvectors = _eigh(gram)  # ascending
    top = eigenvectors[:, torch.argsort(eigenvalues, descending=True)[:rank]]  # [H, r]
    flip = top[top.abs().argmax(dim=0), torch.arange(rank, device=top.device)].sign()
    top = top * torch.where(flip == 0, torch.ones_like(flip), flip)
    down = top.T.contiguous().float()  # B: [r, H]
    up = torch.empty(vocab, rank, dtype=torch.float32, device=weight.device)
    for start in range(0, vocab, chunk):
        up[start : start + chunk] = (weight[start : start + chunk].double() @ top).float()
    return up, down


def energy_retention(weight: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> float:
    """Share of the squared Frobenius norm of ``weight`` that ``up @ down`` keeps (1.0 is exact)."""
    kept = 0.0
    for start in range(0, weight.shape[0], 16384):
        kept += float((up[start : start + 16384].double() @ down.double()).pow(2).sum())
    return kept / float(weight.double().pow(2).sum())


# --------------------------------------------------------------------------- scores and loss


def rms_norm(hidden: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The drafter's output RMSNorm, written exactly as TorchSpec's ``_rmsnorm_logits`` does (fp32 statistics)."""
    h32 = hidden.float()
    rstd = torch.rsqrt(h32.pow(2).mean(-1, keepdim=True) + eps)
    return (h32 * rstd).to(hidden.dtype) * norm_weight


def dense_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact dense-head logits in fp32 (a bf16 matmul, as in training and serving)."""
    return F.linear(hidden, weight).float()


def low_rank_logits(hidden: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """Candidate scores ``A (B h)`` in fp32: bf16 matmuls from the fp32 master factors, as served."""
    return F.linear(F.linear(hidden, down.to(hidden.dtype)), up.to(hidden.dtype)).float()


def _kl_chunk(hidden: torch.Tensor, weight: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        teacher = F.log_softmax(dense_logits(hidden, weight), dim=-1)
    student = F.log_softmax(low_rank_logits(hidden, up, down), dim=-1)
    return (teacher.exp() * (teacher - student)).sum()


def candidate_kl_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    token_chunk: int = 1024,
) -> torch.Tensor:
    """Sum over tokens of ``KL(softmax(W h) || softmax(A B h))``.

    ``hidden [N, H]`` is the normalised drafter output, detached by the caller. Tokens are processed in chunks and
    each chunk is recomputed in the backward pass, so the ``N x V`` score matrices are never held together.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, hidden.shape[0], token_chunk):
        part = hidden[start : start + token_chunk]
        total = total + checkpoint(_kl_chunk, part, weight, up, down, use_reentrant=False)
    return total


@torch.no_grad()
def candidate_stats(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    ks: Sequence[int] = (1, 8, 128),
    num_candidates: int = 128,
    target_tokens: torch.Tensor | None = None,
    token_chunk: int = 1024,
) -> dict[str, float]:
    """Sums (not means) over the tokens of ``hidden``, so callers can add them across batches and ranks.

    - ``recall@k``: the dense head's top-1 token is among the ``k`` best candidate scores. Ties count against the
      head, so a token only counts when at most ``k`` scores are greater than or equal to its own.
    - ``mass@k``: the dense head's softmax probability inside the ``k`` best candidates.
    - ``restricted_match`` / ``dense_match`` (only with ``target_tokens``): the draft's argmax equals the target's
      token, for the argmax taken over the ``num_candidates`` shortlist of exact logits and over the full vocabulary.
      Their ratio is what a shortlist miss costs in accepted tokens.
    """
    k_max = max(max(ks), num_candidates)
    out: dict[str, float] = {"count": 0.0, "kl": 0.0}
    for k in ks:
        out[f"recall@{k}"] = 0.0
        out[f"mass@{k}"] = 0.0
    if target_tokens is not None:
        out["restricted_match"] = 0.0
        out["dense_match"] = 0.0
    for start in range(0, hidden.shape[0], token_chunk):
        part = hidden[start : start + token_chunk]
        z = dense_logits(part, weight)
        s = low_rank_logits(part, up, down)
        log_p = F.log_softmax(z, dim=-1)
        p = log_p.exp()
        out["count"] += part.shape[0]
        out["kl"] += float((p * (log_p - F.log_softmax(s, dim=-1))).sum())
        top1 = z.argmax(-1)
        at_or_above = (s >= s.gather(1, top1[:, None])).sum(-1)  # includes the token itself
        values, indices = s.topk(min(k_max, s.shape[-1]), dim=-1)
        mass = p.gather(1, indices).cumsum(-1)
        for k in ks:
            out[f"recall@{k}"] += float((at_or_above <= k).sum())
            out[f"mass@{k}"] += float(mass[:, min(k, mass.shape[-1]) - 1].sum())
        if target_tokens is not None:
            tokens = target_tokens[start : start + token_chunk]
            shortlist = indices[:, :num_candidates]
            exact = z.gather(1, shortlist)
            restricted = shortlist.gather(1, exact.argmax(-1, keepdim=True)).squeeze(1)
            out["restricted_match"] += float((restricted == tokens).sum())
            out["dense_match"] += float((top1 == tokens).sum())
    return out


def merge_stats(parts: Sequence[Mapping[str, float]]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for part in parts:
        for key, value in part.items():
            merged[key] = merged.get(key, 0.0) + float(value)
    return merged


def summarize_stats(stats: Mapping[str, float]) -> dict[str, float]:
    """Per-token means of :func:`candidate_stats` sums (the sample count itself is kept as ``count``)."""
    count = max(float(stats["count"]), 1.0)
    return {key: (value if key == "count" else value / count) for key, value in stats.items()}


def simulated_acceptance(per_depth_match: Sequence[float]) -> float:
    """TorchSpec's ``simulated_acc_len``: the expected number of accepted draft tokens from per-depth accuracies."""
    cumulative, total = 1.0, 0.0
    for accuracy in per_depth_match:
        cumulative *= accuracy
        total += cumulative
    return total


# --------------------------------------------------------------------------- export contract


def head_config(rank: int, num_candidates: int) -> dict[str, Any]:
    return {"type": "low_rank", "rank": int(rank), "num_candidates": int(num_candidates)}


def stage2_config(dense_config: Mapping[str, Any], rank: int, num_candidates: int) -> dict[str, Any]:
    """The stage-1 ``config.json`` with the candidate-head section added (nothing else changes)."""
    config = dict(dense_config)
    config["efficient_lm_head_config"] = head_config(rank, num_candidates)
    return config


def stage2_tensors(dense: Mapping[str, torch.Tensor], up: torch.Tensor, down: torch.Tensor) -> dict[str, torch.Tensor]:
    """Stage-1 tensors untouched, plus the two factors in bf16 under the names the EAGLE-4 harness loads."""
    stale = [name for name in (HEAD_WEIGHT, DOWN_WEIGHT) if name in dense]
    if stale:
        raise ValueError(f"the dense export already has candidate-head tensors: {stale}")
    tensors = dict(dense)
    tensors[HEAD_WEIGHT] = up.to(torch.bfloat16).contiguous()
    tensors[DOWN_WEIGHT] = down.to(torch.bfloat16).contiguous()
    return tensors


def contract_problems(shapes: Mapping[str, tuple[tuple[int, ...], str]], config: Mapping[str, Any]) -> list[str]:
    """Violations of the EAGLE-4 harness's export contract; empty when the export is loadable.

    ``shapes`` maps tensor name to ``(shape, dtype name)``, so this works on a safetensors header without loading
    weights.
    """
    problems: list[str] = []
    head = config.get("efficient_lm_head_config")
    if not isinstance(head, Mapping):
        return ["config.json has no efficient_lm_head_config"]
    extra = sorted(set(head) - HEAD_CONFIG_KEYS)
    if extra:
        problems.append(f"efficient_lm_head_config has keys the harness rejects: {extra}")
    if head.get("type") != "low_rank":
        problems.append(f"efficient_lm_head_config.type must be 'low_rank', got {head.get('type')!r}")
    rank, candidates = head.get("rank"), head.get("num_candidates")
    vocab, hidden = config.get("vocab_size"), config.get("hidden_size")
    if config.get("draft_vocab_size") != vocab:
        problems.append(f"draft_vocab_size {config.get('draft_vocab_size')} != vocab_size {vocab} (no reduced vocab)")
    if config.get("num_hidden_layers") != 1:
        problems.append(f"num_hidden_layers must be 1, got {config.get('num_hidden_layers')}")
    if "LlamaForCausalLMEagle4" not in (config.get("architectures") or ()):
        problems.append("architectures must contain LlamaForCausalLMEagle4")
    if not (isinstance(rank, int) and isinstance(candidates, int) and rank > 0 and 0 < candidates <= (vocab or 0)):
        problems.append(f"rank {rank!r} / num_candidates {candidates!r} must be positive integers (K <= vocab)")
    expected = {
        HEAD_WEIGHT: ((vocab, rank), "BF16"),
        DOWN_WEIGHT: ((rank, hidden), "BF16"),
        DENSE_WEIGHT: ((vocab, hidden), None),
    }
    for name, (shape, dtype) in expected.items():
        if name not in shapes:
            problems.append(f"missing tensor {name}")
            continue
        got_shape, got_dtype = shapes[name]
        if tuple(got_shape) != shape:
            problems.append(f"{name} has shape {tuple(got_shape)}, expected {shape}")
        if dtype is not None and got_dtype != dtype:
            problems.append(f"{name} has dtype {got_dtype}, expected {dtype}")
    return problems


def identical_outside_head(dense: Mapping[str, torch.Tensor], stage2: Mapping[str, torch.Tensor]) -> list[str]:
    """Names whose tensors differ between the stage-1 and stage-2 exports, excluding the two new factors."""
    problems = [f"missing {name}" for name in dense if name not in stage2]
    problems += [
        f"unexpected {name}" for name in stage2 if name not in dense and name not in (HEAD_WEIGHT, DOWN_WEIGHT)
    ]
    for name, tensor in dense.items():
        other = stage2.get(name)
        if other is not None and (other.dtype != tensor.dtype or not torch.equal(other, tensor)):
            problems.append(f"{name} changed")
    return problems
