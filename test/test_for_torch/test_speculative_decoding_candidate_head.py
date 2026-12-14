#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""EAGLE-4 stage 2: the low-rank candidate head's initialisation, loss, metrics and export contract."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "experimental"
    / "speculative_decoding"
    / "eagle3"
    / "common"
    / "scripts"
    / "candidate_head.py"
)
spec = importlib.util.spec_from_file_location("candidate_head", SCRIPT)
assert spec is not None and spec.loader is not None
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)


def _dense(vocab: int = 96, hidden: int = 24, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    # A decaying spectrum, like a trained head, so a low-rank fit is meaningful.
    scale = torch.linspace(2.0, 0.05, hidden)
    return torch.randn(vocab, hidden, generator=generator) * scale


def test_svd_init_matches_the_best_rank_r_approximation() -> None:
    weight = _dense()
    up, down = ch.svd_init(weight, rank=6, chunk=17)
    try:
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
    except RuntimeError:  # a ROCm torch build has no CPU LAPACK
        u, s, vh = (t.cpu() for t in torch.linalg.svd(weight.double().cuda(), full_matrices=False))
    best = (u[:, :6] * s[:6]) @ vh[:6]
    assert up.shape == (96, 6) and down.shape == (6, 24) and up.dtype == down.dtype == torch.float32
    assert torch.allclose((up @ down).double(), best, atol=1e-4)
    assert ch.energy_retention(weight, up, down) == pytest.approx(float((s[:6] ** 2).sum() / (s**2).sum()), abs=1e-5)


def test_svd_init_is_deterministic_and_independent_of_the_chunk_size() -> None:
    weight = _dense()
    first = ch.svd_init(weight, rank=5, chunk=8)
    second = ch.svd_init(weight, rank=5, chunk=64)
    assert torch.allclose(first[1], second[1], atol=1e-6) and torch.allclose(first[0], second[0], atol=1e-5)
    again = ch.svd_init(weight, rank=5, chunk=8)
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])


def test_svd_init_rejects_an_impossible_rank() -> None:
    with pytest.raises(ValueError, match="rank must be"):
        ch.svd_init(_dense(), rank=25)


def test_kl_is_zero_for_the_exact_factorisation_and_positive_otherwise() -> None:
    weight = _dense().bfloat16()
    hidden = torch.randn(10, 24).bfloat16()
    full_up, full_down = ch.svd_init(weight.float(), rank=24)
    low_up, low_down = ch.svd_init(weight.float(), rank=3)
    exact = ch.candidate_kl_sum(hidden, weight, full_up, full_down)
    coarse = ch.candidate_kl_sum(hidden, weight, low_up, low_down)
    assert float(exact) / 10 < 5e-3  # bf16 matmuls leave a little rounding
    assert float(coarse) / 10 > 10 * float(exact) / 10


def test_kl_matches_a_direct_computation_and_does_not_depend_on_the_chunking() -> None:
    weight = _dense().float()
    hidden = torch.randn(13, 24)
    up, down = ch.svd_init(weight, rank=4)
    up, down = up + 0.01 * torch.randn_like(up), down
    p = torch.softmax(hidden @ weight.T, -1)
    q = torch.log_softmax(hidden @ down.T @ up.T, -1)
    direct = (p * (p.log() - q)).sum()
    for chunk in (1, 4, 100):
        assert torch.allclose(ch.candidate_kl_sum(hidden, weight, up, down, token_chunk=chunk), direct, rtol=1e-4)


def test_gradient_reaches_only_the_factors_and_descends() -> None:
    weight = _dense().float()
    hidden = torch.randn(32, 24)
    up, down = ch.svd_init(weight, rank=4)
    up.requires_grad_(True)
    down.requires_grad_(True)
    weight.requires_grad_(True)
    ch.candidate_kl_sum(hidden, weight, up, down, token_chunk=8).backward()
    assert up.grad is not None and down.grad is not None and float(up.grad.abs().sum()) > 0
    assert weight.grad is None  # the dense head is the teacher: it is detached inside the loss
    before = float(ch.candidate_kl_sum(hidden, weight.detach(), up, down))
    with torch.no_grad():
        up -= 1e-3 * up.grad
        down -= 1e-3 * down.grad
    assert float(ch.candidate_kl_sum(hidden, weight.detach(), up, down)) < before


def test_recall_counts_ties_against_the_head() -> None:
    vocab, hidden_size = 8, 4
    weight = torch.eye(vocab, hidden_size * 2)[:, :hidden_size]  # the dense head: token i fires on feature i % 4
    weight = torch.zeros(vocab, hidden_size)
    weight[:4] = torch.eye(4)
    hidden = torch.tensor([[5.0, 0.0, 0.0, 0.0]])  # dense top-1 is token 0
    # A flat candidate head scores every token identically: everything ties with the target.
    up, down = torch.zeros(vocab, 1), torch.zeros(1, hidden_size)
    stats = ch.candidate_stats(hidden, weight, up, down, ks=(1, 4, 8), num_candidates=4)
    assert stats["recall@1"] == 0 and stats["recall@4"] == 0 and stats["recall@8"] == 1
    # A head that scores the target highest and uniquely.
    up = torch.tensor([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
    down = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    stats = ch.candidate_stats(hidden, weight, up, down, ks=(1, 4), num_candidates=4)
    assert stats["recall@1"] == 1 and stats["recall@4"] == 1


def test_stats_report_shortlist_mass_and_restricted_acceptance() -> None:
    weight = _dense().bfloat16()
    hidden = torch.randn(40, 24).bfloat16()
    full_up, full_down = ch.svd_init(weight.float(), rank=24)
    z = ch.dense_logits(hidden, weight)
    target = z.argmax(-1)
    perfect = ch.candidate_stats(
        hidden, weight, full_up, full_down, ks=(1, 96), num_candidates=16, target_tokens=target
    )
    assert perfect["recall@96"] == 40 and perfect["mass@96"] == pytest.approx(40, rel=1e-4)
    assert perfect["dense_match"] == 40 and perfect["restricted_match"] >= 38  # a full-rank head misses almost nothing
    low_up, low_down = ch.svd_init(weight.float(), rank=2)
    coarse = ch.candidate_stats(hidden, weight, low_up, low_down, ks=(1, 96), num_candidates=4, target_tokens=target)
    assert coarse["restricted_match"] <= coarse["dense_match"] and coarse["recall@1"] <= perfect["recall@1"]
    merged = ch.merge_stats([perfect, coarse])
    assert merged["count"] == 80 and ch.summarize_stats(merged)["count"] == 80


def test_simulated_acceptance_is_the_running_product() -> None:
    assert ch.simulated_acceptance([0.5, 0.5, 0.5]) == pytest.approx(0.5 + 0.25 + 0.125)


def _header(tensors: dict[str, torch.Tensor]) -> dict[str, tuple[tuple[int, ...], str]]:
    names = {torch.bfloat16: "BF16", torch.float32: "F32"}
    return {name: (tuple(tensor.shape), names[tensor.dtype]) for name, tensor in tensors.items()}


def _stage1(vocab: int = 40, hidden: int = 12) -> tuple[dict[str, torch.Tensor], dict]:
    tensors = {
        "lm_head.weight": torch.randn(vocab, hidden).bfloat16(),
        "embed_tokens.weight": torch.randn(vocab, hidden).bfloat16(),
        "fc.weight": torch.randn(hidden, hidden * 3).bfloat16(),
    }
    config = {
        "architectures": ["LlamaForCausalLMEagle4"],
        "vocab_size": vocab,
        "draft_vocab_size": vocab,
        "hidden_size": hidden,
        "num_hidden_layers": 1,
    }
    return tensors, config


def test_export_adds_only_the_two_factors_and_satisfies_the_contract() -> None:
    dense, config = _stage1()
    up, down = ch.svd_init(dense["lm_head.weight"].float(), rank=5)
    tensors = ch.stage2_tensors(dense, up, down)
    out_config = ch.stage2_config(config, rank=5, num_candidates=16)
    assert set(tensors) - set(dense) == {ch.HEAD_WEIGHT, ch.DOWN_WEIGHT}
    assert tensors[ch.HEAD_WEIGHT].shape == (40, 5) and tensors[ch.DOWN_WEIGHT].shape == (5, 12)
    assert out_config["efficient_lm_head_config"] == {"type": "low_rank", "rank": 5, "num_candidates": 16}
    assert "efficient_lm_head_config" not in config  # the stage-1 config is not modified in place
    assert ch.contract_problems(_header(tensors), out_config) == []
    assert ch.identical_outside_head(dense, tensors) == []


def test_contract_rejects_each_violation_the_harness_would() -> None:
    dense, config = _stage1()
    up, down = ch.svd_init(dense["lm_head.weight"].float(), rank=5)
    tensors = ch.stage2_tensors(dense, up, down)
    good = ch.stage2_config(config, 5, 16)

    assert "no efficient_lm_head_config" in ch.contract_problems(_header(tensors), config)[0]
    assert any(
        "rejects" in p
        for p in ch.contract_problems(
            _header(tensors),
            {**good, "efficient_lm_head_config": {**good["efficient_lm_head_config"], "smooth_factor": 10}},
        )
    )
    assert any(
        "type must be" in p
        for p in ch.contract_problems(
            _header(tensors),
            {**good, "efficient_lm_head_config": {**good["efficient_lm_head_config"], "type": "weighted_low_rank"}},
        )
    )
    assert any(
        "draft_vocab_size" in p for p in ch.contract_problems(_header(tensors), {**good, "draft_vocab_size": 20})
    )
    assert any(
        "num_hidden_layers" in p for p in ch.contract_problems(_header(tensors), {**good, "num_hidden_layers": 2})
    )
    wrong_rank = ch.stage2_config(config, 6, 16)
    assert any(ch.HEAD_WEIGHT in p and "shape" in p for p in ch.contract_problems(_header(tensors), wrong_rank))
    float_header = _header({**tensors, ch.HEAD_WEIGHT: tensors[ch.HEAD_WEIGHT].float()})
    assert any("dtype" in p for p in ch.contract_problems(float_header, good))
    missing = {k: v for k, v in _header(tensors).items() if k != ch.DOWN_WEIGHT}
    assert any("missing tensor" in p for p in ch.contract_problems(missing, good))


def test_export_refuses_a_stage1_that_already_has_the_head_and_detects_a_changed_tensor() -> None:
    dense, _ = _stage1()
    up, down = ch.svd_init(dense["lm_head.weight"].float(), rank=5)
    tensors = ch.stage2_tensors(dense, up, down)
    with pytest.raises(ValueError, match="already has candidate-head"):
        ch.stage2_tensors(tensors, up, down)
    tampered = dict(tensors)
    tampered["lm_head.weight"] = tensors["lm_head.weight"] + 1
    assert ch.identical_outside_head(dense, tampered) == ["lm_head.weight changed"]
