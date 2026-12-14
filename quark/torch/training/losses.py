#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Distillation losses for ``QADTrainer``.

The built-in losses ``KLDivergenceLoss`` and ``JSDLoss`` compare the next-token distributions of the student and the
teacher, computed from their logits :math:`z` at temperature :math:`T` as :math:`\\mathrm{softmax}(z / T)`, and are
multiplied by :math:`T^2`. ``KDLoss`` names their supported configurations, e.g.
``QADTrainer(loss_fn=KDLoss.JSD, temperature=2.0, ...)``. ``HiddenStateLoss`` and ``AttentionLoss`` wrap the loss functions of
``quark.torch.algorithm.qad_trainer.losses``, ``CompletionMaskedLoss`` and ``OnPolicyLoss`` apply a loss on the logits to
selected tokens, and ``SumLoss`` combines losses.

A custom distillation loss subclasses ``QADLoss`` and implements ``__call__``, which receives the full outputs of the
student and the teacher, and the batch. For the concepts and an example, see :doc:`/pytorch/qat_qad`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from transformers.utils import ModelOutput

__all__ = [
    "AttentionLoss",
    "CompletionMaskedLoss",
    "HiddenStateLoss",
    "JSDLoss",
    "KDLoss",
    "KLDivergenceLoss",
    "KLDReduction",
    "OnPolicyLoss",
    "QADLoss",
    "SumLoss",
]


class QADLoss(ABC):
    """Base class of the distillation losses of ``QADTrainer``.

    A subclass implements ``__call__``, which returns the loss of a micro-batch from the student and teacher outputs.
    """

    model_kwargs: Mapping[str, Any] = MappingProxyType({})
    """Extra keyword arguments of the student and teacher forwards, e.g. ``{"output_hidden_states": True}``."""

    @abstractmethod
    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        :param student_outputs: Outputs of the student forward (with grad), e.g. a ``CausalLMOutput``.
        :param teacher_outputs: Outputs of the teacher forward (no grad), on the device of ``student_outputs["logits"]``.
        :param inputs: The batch, including ``labels`` if the dataset has them.
        :return: The loss, a mean over the micro-batch. ``QADTrainer`` divides it by the number of gradient
            accumulation steps.
        """


class KLDReduction(StrEnum):
    """Reduction of ``KLDivergenceLoss`` over the tokens of a batch."""

    TOKEN = "token"
    """Average over all tokens of the batch."""
    BATCHMEAN = "batchmean"
    """Sum over the sequence, average over the batch, i.e. ``seq_len`` times ``TOKEN`` (the reduction of the
    removed ``quark.torch.algorithm.qad_trainer.QADTrainer``)."""


class KLDivergenceLoss(QADLoss):
    """
    Forward KL divergence from the teacher to the student, :math:`T^2 \\, \\mathrm{KL}(p_\\mathrm{teacher} \\| p_\\mathrm{student})`,
    between the next-token distributions at temperature :math:`T`.

    The default loss of ``QADTrainer``.

    :param temperature: Softmax temperature :math:`T`. Default: ``1.0``.
    :param reduction: Reduction over the tokens of the batch. Default: ``KLDReduction.TOKEN`` (mean over tokens).
    """

    def __init__(self, temperature: float = 1.0, reduction: KLDReduction = KLDReduction.TOKEN) -> None:
        self.temperature = temperature
        self.reduction = KLDReduction(reduction)

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        student_logits, teacher_logits = student_outputs["logits"], teacher_outputs["logits"]
        if self.reduction == KLDReduction.TOKEN:
            from quark.torch.algorithm.qad_trainer.losses import kd_logit_loss

            return kd_logit_loss(student_logits, teacher_logits, self.temperature)

        loss = F.kl_div(
            F.log_softmax(student_logits / self.temperature, dim=-1),
            F.softmax(teacher_logits / self.temperature, dim=-1),
            reduction="batchmean",
        )
        return loss * self.temperature**2


class JSDLoss(QADLoss):
    """
    Jensen-Shannon divergence between the teacher and the student next-token distributions at temperature :math:`T`,
    averaged over the tokens and multiplied by :math:`T^2`.

    The JSD is the mean of the KL divergences of the two distributions to their average
    :math:`m = (p_\\mathrm{teacher} + p_\\mathrm{student}) / 2`. It is computed in chunks of the vocabulary, to save
    memory on large vocabularies.

    :param temperature: Softmax temperature :math:`T`. Default: ``1.0``.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = temperature

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        from quark.torch.algorithm.qad_trainer.losses import kd_jsd_loss

        return kd_jsd_loss(student_outputs["logits"], teacher_outputs["logits"], self.temperature)


class KDLoss(StrEnum):
    """Built-in distillation losses of ``QADTrainer``, passed as ``QADTrainer(loss_fn=...)`` with their temperature
    ``QADTrainer(temperature=...)``."""

    KL = "kl"
    """``KLDivergenceLoss`` averaged over tokens."""
    KL_BATCHMEAN = "kl_batchmean"
    """``KLDivergenceLoss`` summed over the sequence and averaged over the batch."""
    JSD = "jsd"
    """``JSDLoss``."""

    def build(self, temperature: float = 1.0) -> QADLoss:
        """Returns the loss with the softmax temperature ``temperature``."""
        if self == KDLoss.KL:
            return KLDivergenceLoss(temperature, KLDReduction.TOKEN)
        if self == KDLoss.KL_BATCHMEAN:
            return KLDivergenceLoss(temperature, KLDReduction.BATCHMEAN)
        return JSDLoss(temperature)


class HiddenStateLoss(QADLoss):
    """MSE between the student and teacher hidden states, averaged over layers."""

    model_kwargs = MappingProxyType({"output_hidden_states": True})

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        from quark.torch.algorithm.qad_trainer.losses import kd_hidden_loss

        return kd_hidden_loss(student_outputs["hidden_states"], teacher_outputs["hidden_states"])


class AttentionLoss(QADLoss):
    """KL(teacher || student) between the attention maps, averaged over layers, heads and queries."""

    model_kwargs = MappingProxyType({"output_attentions": True})

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        from quark.torch.algorithm.qad_trainer.losses import kd_attention_loss

        return kd_attention_loss(student_outputs["attentions"], teacher_outputs["attentions"])


class SumLoss(QADLoss):
    """Weighted sum of losses: ``SumLoss((1.0, KDLoss.JSD.build()), (0.5, HiddenStateLoss()))``."""

    def __init__(self, *weighted_losses: tuple[float, QADLoss]) -> None:
        self.weighted_losses = weighted_losses
        self.model_kwargs = MappingProxyType(
            {k: v for _, loss in weighted_losses for k, v in loss.model_kwargs.items()}
        )

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        total = sum(weight * loss(student_outputs, teacher_outputs, inputs) for weight, loss in self.weighted_losses)
        assert isinstance(total, torch.Tensor), "SumLoss needs at least one loss."
        return total


class CompletionMaskedLoss(QADLoss):
    """
    ``kd_loss`` on the logits of the completion tokens only, i.e. those after the last occurrence of ``marker`` in each
    sequence of ``inputs["input_ids"]``. A sequence without the marker is not masked. If no token is selected, the loss
    is a zero that is connected to the student's graph.

    :param kd_loss: Loss on the logits only (e.g. ``KDLoss.JSD.build(temperature)``). It receives the selected logits
        as a single sequence, and an empty batch.
    :param tokenizer: Tokenizer that encodes ``marker``.
    :param marker: Text that ends the prompt. Default: ``"Answer:"``.
    """

    def __init__(self, kd_loss: QADLoss, tokenizer: Any, marker: str = "Answer:") -> None:
        self.kd_loss, self.tokenizer, self.marker = kd_loss, tokenizer, marker

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        from transformers.modeling_outputs import CausalLMOutput

        from quark.torch.algorithm.qad_trainer.losses import build_completion_mask

        student_logits, teacher_logits = student_outputs["logits"], teacher_outputs["logits"]
        active = (
            build_completion_mask(inputs["input_ids"], self.tokenizer, self.marker)[:, : student_logits.shape[1]] > 0
        )
        if not active.any():
            return (student_logits * 0.0).sum()
        return self.kd_loss(
            CausalLMOutput(logits=student_logits[active].unsqueeze(0)),
            CausalLMOutput(logits=teacher_logits[active].unsqueeze(0)),
            {},
        )


class OnPolicyLoss(QADLoss):
    """
    On-policy distillation: every ``every`` calls (micro-batches), the student samples a continuation of the first
    ``prompt_len`` tokens of the batch and ``kd_loss`` is computed on the generated tokens. Its weight ramps linearly
    from 0 to ``alpha`` over the first ``ramp_calls`` calls. The other calls return 0. Add it to the off-policy loss
    with ``SumLoss``.

    :param kd_loss: Loss on the logits only (e.g. ``KDLoss.JSD.build(temperature)``).
    """

    def __init__(
        self,
        kd_loss: QADLoss,
        student: torch.nn.Module,
        teacher: torch.nn.Module,
        *,
        every: int,
        alpha: float,
        ramp_calls: int = 0,
        prompt_len: int = 64,
        max_gen_len: int = 256,
        gen_temperature: float = 0.7,
        pad_token_id: int = 0,
    ) -> None:
        self.kd_loss, self.student, self.teacher = kd_loss, student, teacher
        self.every, self.alpha, self.ramp_calls = every, alpha, ramp_calls
        self.prompt_len, self.max_gen_len, self.gen_temperature = prompt_len, max_gen_len, gen_temperature
        self.pad_token_id = pad_token_id
        self.calls = 0

    def __call__(
        self, student_outputs: ModelOutput, teacher_outputs: ModelOutput, inputs: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        from transformers.modeling_outputs import CausalLMOutput

        from quark.torch.algorithm.qad_trainer.losses import on_policy_kd_step

        zero = student_outputs["logits"].new_zeros(())
        # Evaluation runs without gradients: it neither generates nor advances the schedule.
        if not torch.is_grad_enabled():
            return zero
        self.calls += 1
        if self.calls % self.every != 0:
            return zero
        weight = self.alpha * min(1.0, self.calls / self.ramp_calls) if self.ramp_calls > 0 else self.alpha
        loss, _ = on_policy_kd_step(
            self.student,
            self.teacher,
            inputs["input_ids"][:, : self.prompt_len],
            max_gen_len=self.max_gen_len,
            gen_temperature=self.gen_temperature,
            kd_temperature=1.0,  # `kd_loss` has its own temperature
            # `inputs` are those of the batch, not of the generated tokens, so `kd_loss` only gets the logits.
            kd_loss_fn=lambda s, t, _: self.kd_loss(CausalLMOutput(logits=s), CausalLMOutput(logits=t), {}),
            kd_alpha=1.0,
            pad_token_id=self.pad_token_id,
        )
        return zero if loss is None else weight * loss.to(zero.device)
