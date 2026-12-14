#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU tests for the EAGLE draft: sliding-window attention, cached TTT attention and config derivation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from quark.experimental.speculative_decoding.config import EagleArchitectureConfig, TrainConfig
from quark.experimental.speculative_decoding.convert import convert
from quark.experimental.speculative_decoding.eagle import modeling_eagle3
from quark.experimental.speculative_decoding.eagle.config import Eagle3Config
from quark.experimental.speculative_decoding.eagle.losses import ttt_forward_kl_loss, ttt_loss
from quark.experimental.speculative_decoding.eagle.modeling_eagle3 import Eagle3DraftModel, TTTKVCache
from quark.experimental.speculative_decoding.extraction.online import OnlineExtractor
from quark.experimental.speculative_decoding.training.trainer import _ttt_forward, train

HIDDEN = 32
VOCAB = 64


def _config(**overrides) -> Eagle3Config:
    kwargs = dict(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        fc_norm=True,
        aux_hidden_state_layer_ids=[0, 1, 2],
    )
    kwargs.update(overrides)
    return Eagle3Config(**kwargs)


def _unroll(model: Eagle3DraftModel, depth: int, t: int, cache: TTTKVCache | None):
    """Run ``depth`` TTT steps on fixed random inputs; returns the per-depth attention outputs."""
    torch.manual_seed(0)
    ids = torch.randint(0, VOCAB, (1, t))
    feature = torch.randn(1, t, HIDDEN)
    base = torch.arange(t).unsqueeze(0)
    outs = []
    for k in range(depth):
        logits, feature = model.step(ids, feature, base + k, cache)
        outs.append(logits)
    return outs


def _reference_cached_attention(attn, q, keys, values, window):
    """Dense attention over [step-0 keys | every depth's keys] with an explicit per-query mask."""
    b, h, t, d = q.shape
    depth = len(keys) - 1
    k_all = torch.cat([keys[0], *keys[1:]], dim=2)  # [B, H, (1+depth)*T, D]
    v_all = torch.cat([values[0], *values[1:]], dim=2)
    mask = torch.zeros(t, (1 + depth) * t, dtype=torch.bool)
    for j in range(t):
        for i in range(t):
            mask[j, i] = i <= j and (window is None or i > j - window)
        for m in range(1, depth + 1):
            mask[j, m * t + j] = True
    scores = (q @ k_all.transpose(-1, -2)) / math.sqrt(d)
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v_all


@pytest.mark.parametrize("window", [None, 3])
def test_cached_attention_matches_dense_reference(window):
    cfg = _config(sliding_window=window)
    attn = Eagle3DraftModel(cfg).layers[0].self_attn
    t, depth = 7, 3
    torch.manual_seed(1)
    cache = TTTKVCache()
    for _ in range(depth + 1):
        cache.append(torch.randn(1, 4, t, 8), torch.randn(1, 4, t, 8))
    q = torch.randn(1, 4, t, 8)
    got = attn._attend_with_cache(q, cache, t)
    want = _reference_cached_attention(attn, q, cache.keys, cache.values, window)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("window", [None, 3])
def test_cached_attention_blocks_match_unblocked_values_and_gradients(window, monkeypatch):
    attn = Eagle3DraftModel(_config(sliding_window=window)).layers[0].self_attn
    t, depth = 7, 3
    torch.manual_seed(2)
    keys = [torch.randn(1, 4, t, 8) for _ in range(depth + 1)]
    values = [torch.randn(1, 4, t, 8) for _ in range(depth + 1)]

    def run(block):
        monkeypatch.setattr(modeling_eagle3, "_QUERY_BLOCK", block)
        cache = TTTKVCache()
        for k, v in zip(keys, values, strict=True):
            cache.append(k.clone().requires_grad_(), v.clone().requires_grad_())
        q = torch.randn(1, 4, t, 8, generator=torch.Generator().manual_seed(3)).requires_grad_()
        out = attn._attend_with_cache(q, cache, t)
        out.square().sum().backward()
        return out, q.grad, cache.keys[0].grad

    whole, blocked = run(t), run(3)
    for a, b in zip(whole, blocked, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_cache_only_changes_depths_after_the_first():
    model = Eagle3DraftModel(_config()).eval()
    with torch.no_grad():
        plain = _unroll(model, 3, 6, None)
        cached = _unroll(model, 3, 6, TTTKVCache())
    torch.testing.assert_close(plain[0], cached[0])
    assert not torch.allclose(plain[1], cached[1], atol=1e-4)


def test_sliding_window_ignores_tokens_outside_the_window():
    window, t = 3, 8
    model = Eagle3DraftModel(_config(sliding_window=window)).eval()
    feature = torch.randn(1, t, HIDDEN)
    ids = torch.randint(0, VOCAB, (1, t))
    pos = torch.arange(t).unsqueeze(0)
    changed_feature = feature.clone()
    changed_feature[:, 0] += 5.0  # position 0 is outside the window of positions >= 3
    changed_ids = ids.clone()
    changed_ids[:, 0] = (ids[:, 0] + 1) % VOCAB
    with torch.no_grad():
        base, _ = model.step(ids, feature, pos)
        other, _ = model.step(changed_ids, changed_feature, pos)
    torch.testing.assert_close(base[:, window:], other[:, window:], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(base[:, 0], other[:, 0])


def test_full_attention_sees_distant_tokens():
    t = 8
    model = Eagle3DraftModel(_config()).eval()
    feature = torch.randn(1, t, HIDDEN)
    ids = torch.randint(0, VOCAB, (1, t))
    pos = torch.arange(t).unsqueeze(0)
    changed = feature.clone()
    changed[:, 0] += 5.0
    with torch.no_grad():
        base, _ = model.step(ids, feature, pos)
        other, _ = model.step(ids, changed, pos)
    assert not torch.allclose(base[:, -1], other[:, -1], atol=1e-4)


def test_invalid_sliding_window_rejected():
    with pytest.raises(ValueError, match="sliding_window"):
        _config(sliding_window=0)


@pytest.mark.parametrize("kv_cache", [True, False])
def test_ttt_forward_backward(kv_cache):
    model = Eagle3DraftModel(_config(sliding_window=4))
    t = 10
    ids = torch.randint(0, VOCAB, (2, t))
    aux = torch.randn(2, t, 3 * HIDDEN)
    out = _ttt_forward(model, ids, aux, torch.ones(2, t), ttt_length=3, position_decay=0.9, kv_cache=kv_cache)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert model.layers[0].self_attn.q_proj.weight.grad is not None


def test_architecture_overrides_and_rope_parameters_fallback():
    target = SimpleNamespace(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=1024,
        rope_parameters={"rope_theta": 1e7, "rope_type": "default"},
    )
    inherited = EagleArchitectureConfig().merged_with_target(target)
    assert (inherited.head_dim, inherited.rope_theta) == (32, 1e7)
    overridden = EagleArchitectureConfig(head_dim=16, rope_theta=5e5, sliding_window=8).merged_with_target(target)
    assert (overridden.head_dim, overridden.rope_theta, overridden.sliding_window) == (16, 5e5, 8)
    target.rope_theta = 123.0  # legacy attribute wins when present
    assert EagleArchitectureConfig().merged_with_target(target).rope_theta == 123.0


class _MultimodalTarget(nn.Module):
    """Wrapper config without top-level text attributes, like Qwen3.5/3.8 ``ForConditionalGeneration``."""

    def __init__(self) -> None:
        super().__init__()
        text = SimpleNamespace(
            hidden_size=HIDDEN,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=VOCAB,
            max_position_embeddings=256,
            rope_parameters={"rope_theta": 1e7},
        )
        self.config = SimpleNamespace(text_config=text)
        self.embed = nn.Embedding(VOCAB, HIDDEN)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed


def test_convert_multimodal_target_with_draft_overrides():
    spec = convert(
        _MultimodalTarget(),
        {
            "aux_hidden_layers": [1, 3, 5],
            "eagle_architecture_config": {"head_dim": 8, "sliding_window": 16, "rms_norm_eps": 1e-6},
            "ttt_kv_cache": False,
        },
        dtype=torch.float32,
    )
    cfg = spec.eagle_config
    assert (cfg.head_dim, cfg.rope_theta, cfg.sliding_window) == (8, 1e7, 16)
    assert spec.ttt_kv_cache is False
    assert spec.draft.layers[0].self_attn.q_proj.weight.shape == (4 * 8, 2 * HIDDEN)


# --- soft-target forward-KL loss (EAGLE-4 / TorchSpec ``loss_type="forward_kl"``) ---------------------------------
def _soft_ce(logits, target_logits, mask):
    """Independent reference: ``-sum_v p_v log q_v`` averaged over supervised rows."""
    p = F.softmax(target_logits.float(), -1)
    ce = -(p * F.log_softmax(logits.float(), -1)).sum(-1)
    return (ce * mask).sum() / mask.sum().clamp_min(1)


def test_forward_kl_matches_soft_cross_entropy_and_decay_weights():
    torch.manual_seed(0)
    b, t, v = 2, 6, 9
    logits = [torch.randn(b, t - k, v, requires_grad=True) for k in range(3)]
    targets = [torch.randn(b, t - k, v) for k in range(3)]
    mask = torch.ones(b, t)
    mask[0, 4:] = 0
    out = ttt_forward_kl_loss(logits, targets, mask, position_decay=0.5)
    weights = [0.5**k for k in range(3)]
    per_depth = [
        w * _soft_ce(lg, tg, mask[:, : lg.shape[1]]) for w, lg, tg in zip(weights, logits, targets, strict=True)
    ]
    want = sum(per_depth) / sum(weights)
    torch.testing.assert_close(out["loss"], want)
    out["loss"].backward()
    assert all(lg.grad is not None for lg in logits)


def test_forward_kl_with_one_hot_target_equals_hard_cross_entropy():
    torch.manual_seed(0)
    b, t, v = 2, 7, 9
    logits = torch.randn(b, t, v)
    labels = torch.randint(0, v, (b, t))
    one_hot = F.one_hot(labels, v).float() * 80.0
    mask = torch.ones(b, t)
    soft = ttt_forward_kl_loss([logits], [one_hot], mask)["loss"]
    hard = ttt_loss([logits], [labels], mask)["loss"]
    torch.testing.assert_close(soft, hard)


def test_forward_kl_gradient_is_softmax_difference():
    logits = torch.randn(1, 4, 7, requires_grad=True)
    target = torch.randn(1, 4, 7)
    ttt_forward_kl_loss([logits], [target], torch.ones(1, 4))["loss"].backward()
    want = (F.softmax(logits.detach(), -1) - F.softmax(target, -1)) / 4
    torch.testing.assert_close(logits.grad, want)


def test_forward_kl_compressed_vocab_renormalizes_and_skips_out_of_vocab_targets():
    torch.manual_seed(0)
    v_target, v_draft = 10, 4
    d2t = torch.tensor([1, 3, 4, 8])  # target id of each draft row
    t2d = torch.zeros(v_target, dtype=torch.bool)
    t2d[d2t] = True
    logits = torch.randn(1, 3, v_draft)
    target = torch.randn(1, 3, v_target)
    target[0, 0, 0] = 50.0  # top-1 outside the draft vocabulary -> position skipped
    target[0, 1, 3] = 50.0
    target[0, 2, 8] = 50.0
    out = ttt_forward_kl_loss([logits], [target], torch.ones(1, 3), draft_to_target_ids=d2t, target_to_draft_mask=t2d)
    kept = torch.tensor([False, True, True])
    want = _soft_ce(logits, target[..., d2t], kept.float().unsqueeze(0))
    torch.testing.assert_close(out["loss"], want)


def test_forward_kl_with_no_supervised_rows_is_zero_and_differentiable():
    logits = torch.randn(1, 4, 5, requires_grad=True)
    out = ttt_forward_kl_loss([logits], [torch.randn(1, 4, 5)], torch.zeros(1, 4))
    assert out["loss"].item() == 0.0
    out["loss"].backward()
    assert logits.grad is not None


@pytest.mark.parametrize("kv_cache", [True, False])
def test_trainer_forward_kl_shifts_target_logits_like_the_hard_labels(kv_cache):
    """A target peaked on the true next token must reproduce the hard-label loss, depth by depth."""
    torch.manual_seed(0)
    model = Eagle3DraftModel(_config(sliding_window=4)).eval()
    b, t = 2, 9
    ids = torch.randint(0, VOCAB, (b, t))
    aux = torch.randn(b, t, 3 * HIDDEN)
    peaked = torch.zeros(b, t, VOCAB)
    peaked[:, :-1] = F.one_hot(ids[:, 1:], VOCAB).float() * 80.0  # logits at p predict token p + 1
    mask = torch.ones(b, t)
    with torch.no_grad():
        hard = _ttt_forward(model, ids, aux, mask, 3, 0.9, kv_cache)
        soft = _ttt_forward(model, ids, aux, mask, 3, 0.9, kv_cache, peaked)
    torch.testing.assert_close(soft["loss"], hard["loss"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(soft["sim_acc_len"], hard["sim_acc_len"])


def test_trainer_forward_kl_backward():
    model = Eagle3DraftModel(_config())
    ids = torch.randint(0, VOCAB, (2, 8))
    out = _ttt_forward(
        model, ids, torch.randn(2, 8, 3 * HIDDEN), torch.ones(2, 8), 3, 0.9, True, torch.randn(2, 8, VOCAB)
    )
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and model.fc.weight.grad is not None


def test_train_rejects_bad_loss_settings():
    with pytest.raises(ValueError, match="unknown loss_type"):
        train(None, None, TrainConfig(loss_type="mse"))
    with pytest.raises(ValueError, match="online"):
        train(None, None, TrainConfig(loss_type="forward_kl", extraction="offline"))


@pytest.mark.parametrize("flag", [True, False])
def test_online_extractor_returns_logits_only_when_asked(flag):
    spec = SimpleNamespace(target_hidden_states=lambda ids, attn: (torch.zeros(1, 2, 3), torch.ones(1, 2, 5)))
    out = OnlineExtractor(spec, return_logits=flag)(torch.zeros(1, 2, dtype=torch.long))
    assert ("target_logits" in out) is flag


# --- EAGLE-3/4 token/feature alignment and per-depth loss mask ----------------------------------------------------
class _OracleDraft:
    """Stands in for the draft: records what each slot reads and predicts exactly where ``right(k, j)`` holds.

    Under the EAGLE-3/4 alignment, depth ``k`` slot ``j`` reads ``x[j+1+k]`` and its target is ``x[j+2+k]``,
    so an oracle built on that rule scores accuracy 1 only if the trainer supervises exactly those pairs.
    """

    def __init__(self, ids: torch.Tensor, right) -> None:
        self.config = SimpleNamespace(draft_vocab_size=VOCAB, vocab_size=VOCAB)
        self.ids, self.right = ids, right
        self.read: list[torch.Tensor] = []

    def combine_hidden_states(self, aux):
        return aux[..., :4]

    def step(self, tokens, feature, position_ids, cache=None):
        k = len(self.read)
        self.read.append(tokens.clone())
        b, t = tokens.shape
        logits = torch.zeros(b, t, VOCAB)
        for j in range(t):
            target = self.ids[:, j + 2 + k] if j + 2 + k < t else torch.zeros(b, dtype=torch.long)
            hit = self.right(k, j)
            wrong = (target + 1) % VOCAB
            logits[torch.arange(b), j, target if hit else wrong] = 50.0
        return logits, feature


def _oracle_run(right, loss_mask, attention_mask=None, t=10, depth=3):
    ids = torch.randint(1, VOCAB - 1, (2, t))
    draft = _OracleDraft(ids, right)
    out = _ttt_forward(draft, ids, torch.zeros(2, t, 12), loss_mask, depth, 0.8, False, attention_mask=attention_mask)
    return ids, draft, out


def test_draft_reads_the_token_after_the_feature_and_predicts_two_ahead():
    t = 10
    ids, draft, out = _oracle_run(lambda k, j: True, torch.ones(2, t), t=t)
    for k, read in enumerate(draft.read):
        # depth k slot j reads x[j+1+k]
        torch.testing.assert_close(read[:, : t - k - 1], ids[:, k + 1 :])
        assert out[f"acc@{k}"] == 1.0
    assert out["loss"] < 1e-6


def test_loss_mask_shifts_left_one_slot_per_depth():
    t, anchor = 10, 5
    mask = torch.zeros(2, t)
    mask[:, anchor] = 1  # only the token at ``anchor`` is supervised at depth 0; depth k uses slot anchor - k
    _, _, out = _oracle_run(lambda k, j: j == anchor - k, mask, t=t)
    # the oracle is right only at slot anchor-k of depth k: a shared/unshifted mask would give acc 0 for k > 0
    assert [float(out[f"acc@{k}"]) for k in range(3)] == [1.0, 1.0, 1.0]


def test_slots_whose_target_is_right_padding_are_not_supervised():
    t, real = 10, 7
    attention = torch.zeros(2, t, dtype=torch.long)
    attention[:, :real] = 1
    # the oracle is wrong exactly where the hard-label target x[j+2+k] is padding
    _, _, out = _oracle_run(lambda k, j: j + 2 + k < real, torch.ones(2, t), attention, t=t)
    assert [float(out[f"acc@{k}"]) for k in range(3)] == [1.0, 1.0, 1.0]


def test_shift_beyond_sequence_length_is_empty_not_an_error():
    from quark.experimental.speculative_decoding.training.trainer import _shift_tokens

    shifted, valid = _shift_tokens(torch.arange(4).view(1, 4), by=9)
    assert not valid.any() and not shifted.any()
    out = _ttt_forward(
        Eagle3DraftModel(_config()),
        torch.randint(0, VOCAB, (1, 4)),
        torch.randn(1, 4, 3 * HIDDEN),
        torch.ones(1, 4),
        ttt_length=6,
        position_decay=0.8,
    )
    assert torch.isfinite(out["loss"])


def test_position_decay_keeps_its_original_default_and_is_a_recipe_key():
    from quark.experimental.speculative_decoding.run import _CONSUMED

    assert TrainConfig().position_decay == 0.9
    assert "position_decay" in _CONSUMED["training"]


def test_original_alignment_is_the_default_and_pairs_x_k_with_x_k_plus_1():
    spec = convert(_MultimodalTarget(), {"aux_hidden_layers": [1, 3, 5]}, dtype=torch.float32)
    assert spec.ttt_kv_cache is False and spec.ttt_serving_alignment is False

    model = Eagle3DraftModel(_config()).eval()
    t = 6
    ids = torch.randint(0, VOCAB, (1, t))
    aux = torch.randn(1, t, 3 * HIDDEN)
    seen = []
    real_step = model.step
    model.step = lambda tokens, *a, **kw: (seen.append(tokens.clone()), real_step(tokens, *a, **kw))[1]
    _ttt_forward(model, ids, aux, torch.ones(1, t), 3, 0.9, False, serving_alignment=False)
    # Depth k reads x[j+k] in place of x[j+1+k].
    assert torch.equal(seen[0], ids)
    assert torch.equal(seen[1][:, : t - 1], ids[:, 1:])
    seen.clear()
    _ttt_forward(model, ids, aux, torch.ones(1, t), 3, 0.9, False, serving_alignment=True)
    assert torch.equal(seen[0][:, : t - 1], ids[:, 1:])
