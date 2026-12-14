#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU tests for overthinking QAD: leading-space hesitation ids and the penalized-teacher loss."""

import copy

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import TrainingArguments
from transformers.modeling_outputs import CausalLMOutput

from quark.torch.training import HESITATION_WORDS, OverthinkingLoss, QADTrainer, resolve_hesitation_token_ids

VOCAB = 32


class _WordTokenizer:
    """One id per listed string. Any other string encodes as two ids."""

    def __init__(self, words):
        self._id = {word: i + 1 for i, word in enumerate(words)}

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        if text not in self._id:
            return [0, 0]
        return [self._id[text]]


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 8)
        self.head = nn.Linear(8, VOCAB)

    def forward(self, input_ids=None, labels=None, attention_mask=None, **_kwargs):
        del labels, attention_mask
        return CausalLMOutput(logits=self.head(self.emb(input_ids)))


class _DS(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        del index
        ids = torch.arange(8) % VOCAB
        return {"input_ids": ids, "labels": ids.clone()}


def test_hesitation_list_keeps_only_single_token_leading_space_forms():
    assert len(HESITATION_WORDS) == 50
    assert all(word.startswith(" ") for word in HESITATION_WORDS)
    assert " recheck" in HESITATION_WORDS
    # " recheck" is multi-token here, so it is dropped. Bare "Wait" is not in the default list.
    tokenizer = _WordTokenizer([" Wait", " Hmm", " Alternatively"])
    ids = resolve_hesitation_token_ids(tokenizer, words=(" Wait", " Hmm", " recheck"))
    assert ids == [tokenizer._id[" Wait"], tokenizer._id[" Hmm"]]
    assert 0 not in ids


def test_penalty_changes_the_teacher_kl_and_a_live_anchor_is_rejected():
    student = _TinyLM()
    teacher = _TinyLM()
    anchor = copy.deepcopy(student).requires_grad_(False).eval()
    labels = torch.arange(4).unsqueeze(0)
    inputs = {"input_ids": labels, "labels": labels.clone()}
    student_out = student(input_ids=labels)
    teacher_out = teacher(input_ids=labels)

    plain = OverthinkingLoss(
        [3], strength=0.0, anchor=anchor, teacher_kl_weight=1.0, anchor_kl_weight=0.0, ce_weight=0.0
    )
    penalized = OverthinkingLoss(
        [3], strength=2.0, anchor=anchor, teacher_kl_weight=1.0, anchor_kl_weight=0.0, ce_weight=0.0
    )
    assert penalized(student_out, teacher_out, inputs) > plain(student_out, teacher_out, inputs)

    live = OverthinkingLoss(
        [3], strength=1.0, anchor=student, teacher_kl_weight=0.0, anchor_kl_weight=1.0, ce_weight=0.0
    )
    try:
        live(student_out, teacher_out, inputs)
    except RuntimeError as exc:
        assert "frozen" in str(exc).lower() or "trainable" in str(exc).lower()
    else:
        raise AssertionError("a trainable anchor must be rejected")


def test_qad_step_uses_a_separate_teacher_and_a_frozen_anchor():
    student = _TinyLM()
    teacher = copy.deepcopy(student)
    anchor = copy.deepcopy(student).requires_grad_(False).eval()
    args = TrainingArguments(
        output_dir="/tmp/overthinking_qad_test",
        max_steps=1,
        per_device_train_batch_size=1,
        learning_rate=1e-3,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
        remove_unused_columns=False,
    )
    # Defaults match the 27B int3/int4 recipe: 0.4 * teacher KL + 0.6 * anchor KL + 0.2 * CE.
    loss_fn = OverthinkingLoss([3], strength=1.0, anchor=anchor)
    assert (loss_fn.teacher_kl_weight, loss_fn.anchor_kl_weight, loss_fn.ce_weight) == (0.4, 0.6, 0.2)
    trainer = QADTrainer(
        model=student,
        teacher_model=teacher,
        loss_fn=loss_fn,
        kd_alpha=1.0,
        args=args,
        train_dataset=_DS(),
    )
    trainer.create_optimizer()
    trainer.current_gradient_accumulation_steps = 1
    batch = {"input_ids": torch.arange(8).unsqueeze(0), "labels": torch.arange(8).unsqueeze(0)}
    loss = trainer.training_step(student, batch)
    assert torch.isfinite(loss)
    assert any(param.grad is not None and torch.any(param.grad != 0) for param in student.parameters())
    assert all(param.grad is None or torch.all(param.grad == 0) for param in teacher.parameters())
    assert all(not param.requires_grad for param in anchor.parameters())
