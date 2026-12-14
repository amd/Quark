#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Overthinking QAD: train a quantized student against a less hesitant full-precision teacher.

Low-bit quantization makes reasoning models hesitate. The runs that cut tokens without losing
accuracy train a fake-quant student with :py:class:`~quark.torch.training.qad_trainer.QADTrainer` and this loss:

* Teacher — a frozen full-precision copy of the base model, passed as ``teacher_model``. The loss
  subtracts ``strength`` from the logits of the leading-space hesitation tokens. The bias is not a
  weight, and the exported student does not contain it.
* Anchor — a frozen copy of the quantized student taken before training. It is a second module.
  Its KL term keeps the student on answers the quantized model already gets right.
* Cross-entropy — next-token loss on the labels (short correct traces).

With the weights used for the int3 and int4 students::

    0.4 * KL(penalized teacher || student) + 0.6 * KL(anchor || student) + 0.2 * CE

Pass ``kd_alpha=1.0``. The cross-entropy lives in this loss, and a smaller ``kd_alpha`` would add
the model's own loss a second time. The KL is the token average used by
:py:class:`~quark.torch.training.losses.KLDivergenceLoss`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from quark.torch.algorithm.qad_trainer.losses import kd_logit_loss

from .losses import QADLoss

# The 50 hesitation strings, each already carrying its leading space. A tokenizer keeps a string
# only when that leading-space form is exactly one token. On the 1.5B and 27B tokenizers that
# drops " recheck" and leaves 49 ids.
#: Leading-space hesitation strings used by ``resolve_hesitation_token_ids``.
HESITATION_WORDS: tuple[str, ...] = (
    " perhaps",
    " maybe",
    " wait",
    " Wait",
    " actually",
    " hold",
    " Hmm",
    " hmm",
    " Alternatively",
    " alternatively",
    " However",
    " however",
    " instead",
    " Instead",
    " But",
    " but",
    " though",
    " although",
    " yet",
    " rather",
    " unless",
    " otherwise",
    " nonetheless",
    " nevertheless",
    " regardless",
    " still",
    " anyway",
    " Or",
    " or",
    " either",
    " whether",
    " uncertain",
    " unsure",
    " possibly",
    " might",
    " could",
    " another",
    " different",
    " reconsider",
    " rethink",
    " backtrack",
    " retry",
    " recheck",
    " revisit",
    " doubt",
    " confused",
    " wrong",
    " mistake",
    " error",
    " incorrect",
)


def resolve_hesitation_token_ids(
    tokenizer: Any,
    words: tuple[str, ...] | list[str] | None = None,
) -> list[int]:
    """Return the unique ids of hesitation strings that this tokenizer encodes as one token.

    ``words`` defaults to ``HESITATION_WORDS``. Each entry is encoded as given. A string that
    becomes more than one token is dropped, and a second form is not invented from it.
    """
    vocab_words = HESITATION_WORDS if words is None else tuple(words)
    found: list[int] = []
    seen: set[int] = set()
    for word in vocab_words:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            continue
        token_id = int(ids[0])
        if token_id in seen:
            continue
        seen.add(token_id)
        found.append(token_id)
    return found


def _next_token_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy, shifted the same way a causal LM shifts its labels."""
    if logits.ndim != 3:
        raise ValueError(f"student logits should have shape [batch, seq, vocab], got {tuple(logits.shape)}.")
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"labels should have shape {tuple(logits.shape[:2])} to match the logits, got {tuple(labels.shape)}."
        )
    if logits.size(1) < 2:
        raise ValueError("OverthinkingLoss cross-entropy needs a sequence of at least 2 tokens.")
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].to(device=shift_logits.device).contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


class OverthinkingLoss(QADLoss):
    """KL to a penalized full-precision teacher, KL to a frozen quantized anchor, and cross-entropy.

    Pass the full-precision model as ``QADTrainer(teacher_model=...)``. This loss subtracts
    ``strength`` from ``token_ids`` on that teacher's logits. ``anchor`` is a separate frozen
    copy of the quantized student, taken before any optimizer step. ``QADTrainer`` should be
    constructed with ``kd_alpha=1.0``.

    :param token_ids: Hesitation token ids, from ``resolve_hesitation_token_ids``.
    :param strength: How far those logits are lowered. The 27B int3 and int4 runs used ``0.3``.
        The 1.5B int4 run used ``2.0``.
    :param anchor: Frozen copy of the starting quantized student. Required when
        ``anchor_kl_weight`` is positive.
    :param teacher_kl_weight: Weight of ``KL(penalized teacher || student)``. Default: ``0.4``.
    :param anchor_kl_weight: Weight of ``KL(anchor || student)``. Default: ``0.6``.
    :param ce_weight: Weight of the next-token cross-entropy on ``inputs["labels"]``. Default: ``0.2``.
    :param temperature: Softmax temperature of both KL terms. Default: ``1.0``.
    """

    def __init__(
        self,
        token_ids: list[int] | tuple[int, ...],
        strength: float,
        anchor: nn.Module | None = None,
        *,
        teacher_kl_weight: float = 0.4,
        anchor_kl_weight: float = 0.6,
        ce_weight: float = 0.2,
        temperature: float = 1.0,
    ) -> None:
        weights = {
            "teacher_kl_weight": teacher_kl_weight,
            "anchor_kl_weight": anchor_kl_weight,
            "ce_weight": ce_weight,
        }
        negative = [name for name, value in weights.items() if value < 0]
        if negative:
            raise ValueError(f"loss weights should be non-negative, got {', '.join(negative)} < 0.")
        if strength < 0:
            raise ValueError(f"strength is how far hesitation logits are lowered, got {strength}.")
        if temperature <= 0:
            raise ValueError(f"temperature should be positive, got {temperature}.")
        ids = sorted({int(token_id) for token_id in token_ids})
        if teacher_kl_weight > 0.0 and not ids:
            raise ValueError("token_ids is empty, so the teacher penalty would not change any logit.")
        if anchor_kl_weight > 0.0 and anchor is None:
            raise ValueError("anchor_kl_weight is positive, so pass a frozen copy of the quantized student as anchor.")
        self.token_ids = ids
        self.strength = float(strength)
        self.anchor = anchor
        self.teacher_kl_weight = float(teacher_kl_weight)
        self.anchor_kl_weight = float(anchor_kl_weight)
        self.ce_weight = float(ce_weight)
        self.temperature = float(temperature)

    def __call__(self, student_outputs: Any, teacher_outputs: Any, inputs: Any) -> torch.Tensor:
        student_logits = student_outputs["logits"]
        labels = inputs.get("labels")
        if self.ce_weight > 0.0 and labels is None:
            raise ValueError("OverthinkingLoss needs labels for the cross-entropy term.")

        loss = student_logits.new_zeros(())
        if self.teacher_kl_weight > 0.0:
            teacher_logits = teacher_outputs["logits"]
            if self.strength != 0.0:
                teacher_logits = teacher_logits.clone()
                index = torch.tensor(self.token_ids, device=teacher_logits.device, dtype=torch.long)
                teacher_logits[..., index] = teacher_logits[..., index] - self.strength
            loss = loss + self.teacher_kl_weight * kd_logit_loss(student_logits, teacher_logits, self.temperature)
        if self.anchor_kl_weight > 0.0:
            loss = loss + self.anchor_kl_weight * kd_logit_loss(
                student_logits, self._anchor_logits(inputs, student_logits.device), self.temperature
            )
        if self.ce_weight > 0.0:
            loss = loss + self.ce_weight * _next_token_ce(student_logits, labels)
        return loss

    def _anchor_logits(self, inputs: Any, device: torch.device) -> torch.Tensor:
        anchor = self.anchor
        if anchor is None:
            raise ValueError("anchor_kl_weight is positive, so pass a frozen copy of the quantized student as anchor.")
        trainable = [name for name, param in anchor.named_parameters() if param.requires_grad]
        if trainable:
            raise RuntimeError(
                "The anchor still has trainable parameters "
                f"({trainable[0]}). deepcopy the quantized student before training and freeze that copy."
            )
        anchor_inputs = {key: value for key, value in inputs.items() if key in ("input_ids", "attention_mask")}
        was_training = anchor.training
        anchor.eval()
        try:
            with torch.no_grad():
                anchor_outputs = anchor(**anchor_inputs)
        finally:
            if was_training:
                anchor.train()
        return anchor_outputs["logits"].detach().to(device)
