#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU unit tests for the qad_trainer KD loss library.

They are intentionally CPU-only and deterministic so they run on any CI leg.
(The training datasets are tested in ``test_datasets.py``.)
"""

import torch

from quark.torch.algorithm.qad_trainer.losses import (
    build_completion_mask,
    kd_attention_loss,
    kd_hidden_loss,
    kd_jsd_loss,
    masked_ce_loss,
)
from quark.torch.algorithm.qad_trainer.losses.kl_divergence import kd_logit_loss
from quark.torch.algorithm.qad_trainer.losses.on_policy import collect_on_policy_prompts


class _FakeTokenizer:
    """Just enough tokenizer for ``build_completion_mask`` to encode its marker."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 100 for c in text][:8] or [1]


# --------------------------------------------------------------------------- #
# KD loss functions (CPU)
# --------------------------------------------------------------------------- #
def test_kd_logit_and_jsd():
    torch.manual_seed(0)
    s = torch.randn(2, 4, 32)
    t = torch.randn(2, 4, 32)
    assert kd_logit_loss(s, t, temperature=2.0).item() >= 0.0
    # small vocab (single-shot) and large vocab (chunked) JSD paths
    assert kd_jsd_loss(s, t, chunk_size=64).item() >= 0.0
    assert kd_jsd_loss(s, t, chunk_size=8).item() >= 0.0


def test_kd_attention_and_hidden():
    sa = [torch.rand(1, 2, 3, 3), torch.rand(1, 2, 3, 3)]
    ta = [torch.rand(1, 2, 3, 3)]
    assert kd_attention_loss(sa, ta).item() >= 0.0
    sh = [torch.randn(1, 3, 4), torch.randn(1, 3, 4)]
    th = [torch.randn(1, 3, 4)]
    assert kd_hidden_loss(sh, th).item() >= 0.0


def test_masked_losses():
    torch.manual_seed(0)
    ids = torch.randint(1, 50, (2, 12))
    tok = _FakeTokenizer()
    mask = build_completion_mask(ids, tok, marker_text="Answer:")
    assert mask.shape == ids.shape
    s = torch.randn(2, 12, 64)
    labels = ids.clone()
    assert masked_ce_loss(s, labels, mask).item() >= 0.0
    # zero-mask path -> zero loss
    zmask = torch.zeros_like(mask)
    assert masked_ce_loss(s, labels, zmask).item() == 0.0


def test_build_completion_mask_no_marker():
    # marker absent -> whole sequence unmasked (all ones)
    ids = torch.randint(1, 5, (1, 6))

    class _NoMatchTok:
        def encode(self, text, add_special_tokens=False):
            return [999999]  # never occurs in ids

    mask = build_completion_mask(ids, _NoMatchTok())
    assert torch.all(mask == 1.0)

    class _EmptyTok:
        def encode(self, text, add_special_tokens=False):
            return []

    assert torch.all(build_completion_mask(ids, _EmptyTok()) == 1.0)


def test_build_completion_mask_marker_longer_than_seq():
    ids = torch.randint(1, 5, (1, 3))  # seq_len=3

    class _LongTok:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3, 4, 5]  # marker longer than the sequence -> n_windows <= 0

    assert torch.all(build_completion_mask(ids, _LongTok()) == 1.0)


def test_on_policy_kd_step():
    from types import SimpleNamespace

    from quark.torch.algorithm.qad_trainer.losses.on_policy import on_policy_kd_step

    vocab = 16

    class _FakeModel(torch.nn.Module):
        def generate(self, input_ids, max_new_tokens, **kw):
            b = input_ids.shape[0]
            extra = torch.randint(0, vocab, (b, max_new_tokens))
            return torch.cat([input_ids, extra], dim=1)

        def forward(self, input_ids, labels=None):
            b, t = input_ids.shape
            logits = torch.randn(b, t, vocab, requires_grad=True)
            loss = logits.float().mean() if labels is not None else None
            return SimpleNamespace(logits=logits, loss=loss)

    student, teacher = _FakeModel(), _FakeModel()
    prompt = torch.randint(0, vocab, (2, 5))
    loss, kd_val = on_policy_kd_step(
        student,
        teacher,
        prompt,
        max_gen_len=6,
        gen_temperature=0.7,
        kd_temperature=2.0,
        kd_loss_fn=kd_logit_loss,
        kd_alpha=0.8,
        pad_token_id=0,
    )
    assert loss is not None and isinstance(kd_val, float)
    # Too-short generation -> early (None, None) return.
    none_loss, none_kd = on_policy_kd_step(
        student,
        teacher,
        prompt,
        max_gen_len=0,
        gen_temperature=0.7,
        kd_temperature=2.0,
        kd_loss_fn=kd_logit_loss,
        kd_alpha=0.8,
    )
    assert none_loss is None and none_kd is None


def test_collect_on_policy_prompts():
    batches = [{"input_ids": torch.randint(1, 9, (2, 20))} for _ in range(2)]
    loader = batches
    it = iter(loader)
    prompts, new_it = collect_on_policy_prompts(loader, it, prompt_len=5, num_prompts=3, multi_gpu=False)
    assert prompts.shape[1] == 5
    # 1-D input branch (unsqueeze)
    single = [{"input_ids": torch.randint(1, 9, (20,))}]
    prompts2, _ = collect_on_policy_prompts(single, iter(single), prompt_len=4, num_prompts=1)
    assert prompts2.shape[1] == 4
