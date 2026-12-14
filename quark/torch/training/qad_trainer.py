#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quantization-aware distillation (QAD): QAT with a knowledge distillation loss from a full-precision teacher.

``QADTrainer`` differs from ``QATTrainer`` only in how the loss is computed (``compute_loss``)::

    model = ModelQuantizer(quant_config).quantize_model(model, calib_loader)
    trainer = QADTrainer(model=model, teacher_model=teacher, args=args, train_dataset=ds, loss_fn=KDLoss.KL)
    trainer.train()
    model = ModelQuantizer.freeze(trainer.model)
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset
from transformers import (
    BaseImageProcessor,
    DataCollator,
    EvalPrediction,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TrainerCallback,
    TrainingArguments,
)
from transformers.utils import ModelOutput

from quark.common.utils.import_utils import UnavailableObject, is_accelerate_available

from .losses import KDLoss, QADLoss
from .qat_trainer import QATTrainer

if is_accelerate_available():
    from accelerate.utils import send_to_device
else:  # pragma: no cover
    send_to_device = UnavailableObject("accelerate")  # type: ignore[assignment]

if TYPE_CHECKING:
    import datasets

__all__ = ["QADTrainer"]


class QADTrainer(QATTrainer):
    """
    ``QATTrainer`` whose loss is a distillation loss between the student (the quantized model) and a teacher.

    At each step, the teacher runs on the batch without ``labels`` and without gradients, and the loss compares the
    outputs of the student and of the teacher. With the default ``kd_alpha=1.0`` the student's own loss is not
    computed, so the dataset needs no ``labels``.

    The trainer does not move the teacher: put it on the device of the student before training. Its outputs are moved
    to the device of the student logits. For a walkthrough with examples, see :doc:`/pytorch/qat_qad`.

    :param teacher_model: Full-precision teacher. It is put in eval mode and its parameters are frozen in place
        (``requires_grad_(False)``). It is kept as a plain attribute: it is not registered as a submodule of the
        student, not moved by the trainer and not saved in checkpoints.
    :param loss_fn: A built-in ``KDLoss`` (or its string value), or a ``QADLoss`` for a custom loss. Default:
        ``KDLoss.KL``.
    :param temperature: Softmax temperature of a built-in ``KDLoss``. A ``QADLoss`` takes its own settings.
        Default: ``1.0``.
    :param kd_alpha: The loss is ``kd_alpha * kd_loss + (1 - kd_alpha) * model_loss``, ``model_loss`` being the
        model's own loss on the labels. Default: ``1.0`` (distillation only).

    The other arguments are those of ``QATTrainer`` (i.e. of ``transformers.Trainer``), and are documented there.
    All arguments are keyword-only.
    """

    def __init__(
        self,
        *,
        teacher_model: nn.Module,
        loss_fn: KDLoss | QADLoss = KDLoss.KL,
        temperature: float | None = None,
        kd_alpha: float = 1.0,
        model: PreTrainedModel | nn.Module | None = None,
        args: TrainingArguments | None = None,
        data_collator: DataCollator | None = None,
        train_dataset: "Dataset | IterableDataset | datasets.Dataset | None" = None,
        eval_dataset: "Dataset | dict[str, Dataset] | datasets.Dataset | None" = None,
        processing_class: PreTrainedTokenizerBase
        | BaseImageProcessor
        | FeatureExtractionMixin
        | ProcessorMixin
        | None = None,
        model_init: Callable[..., PreTrainedModel] | None = None,
        compute_loss_func: Callable[..., torch.Tensor] | None = None,
        compute_metrics: Callable[[EvalPrediction], dict[str, Any]] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            model_init=model_init,
            compute_loss_func=compute_loss_func,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            optimizer_cls_and_kwargs=optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )

        if isinstance(loss_fn, str):
            if loss_fn not in list(KDLoss):
                raise ValueError(f"loss_fn should be one of {list(map(str, KDLoss))}, got '{loss_fn}'.")
            loss_fn = KDLoss(loss_fn).build(1.0 if temperature is None else temperature)
        elif not isinstance(loss_fn, QADLoss):
            raise TypeError(f"loss_fn should be a KDLoss or a QADLoss, got {type(loss_fn)}.")
        elif temperature is not None:
            raise ValueError("temperature only applies to a built-in KDLoss, set it on the QADLoss instead.")
        if not 0.0 <= kd_alpha <= 1.0:
            raise ValueError(f"kd_alpha should be in [0, 1], got {kd_alpha}.")

        self.teacher_model = teacher_model.eval()
        self.teacher_model.requires_grad_(False)
        self.loss_fn: QADLoss = loss_fn
        self.kd_alpha = kd_alpha

        # The distillation loss is a mean over each micro-batch and does not use `num_items_in_batch`, so the HF
        # `Trainer` has to divide it by the number of gradient accumulation steps.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ModelOutput]:
        # E.g. `output_hidden_states=True` for a loss on the hidden states.
        model_kwargs = dict(self.loss_fn.model_kwargs)
        teacher_inputs = {key: value for key, value in inputs.items() if key != "labels"} | model_kwargs
        with torch.no_grad():
            teacher_outputs = self.teacher_model(**teacher_inputs)

        # The model loss is only computed if it is used.
        outputs = model(**((inputs | model_kwargs) if self.kd_alpha < 1.0 else teacher_inputs))
        teacher_outputs = send_to_device(teacher_outputs, outputs["logits"].device)

        loss = self.loss_fn(outputs, teacher_outputs, inputs)
        if self.kd_alpha < 1.0:
            loss = self.kd_alpha * loss + (1.0 - self.kd_alpha) * outputs["loss"]

        return (loss, outputs) if return_outputs else loss
