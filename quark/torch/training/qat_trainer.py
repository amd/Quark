#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quantization-aware training (QAT) of a model quantized with ``ModelQuantizer``.

The trainer does not quantize. The user quantizes, trains, then freezes and exports::

    model = ModelQuantizer(quant_config).quantize_model(model, calib_loader)
    trainer = QATTrainer(model=model, args=args, train_dataset=ds)
    trainer.train()
    model = ModelQuantizer.freeze(trainer.model)
    export_safetensors(model, out_dir)

The loss is the model's own loss (HF ``Trainer.compute_loss``). Gradients flow through the fake quantizers with a
straight-through estimator (``ScaledFakeQuantizeFunction.backward``).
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
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.nn.modules.mixin import QuantMixin

if TYPE_CHECKING:
    import datasets

logger = ScreenLogger(__name__)

__all__ = ["QATTrainer"]


def _warn_frozen_weight_quantizers(model: nn.Module) -> None:
    """Warns when a trainable weight sits behind a frozen weight quantizer."""
    frozen_trainable = []
    for name, module in model.named_modules():
        if not isinstance(module, QuantMixin):
            continue
        weight = getattr(module, "weight", None)
        weight_quantizer = getattr(module, "_weight_quantizer", None)
        if (
            isinstance(weight, nn.Parameter)
            and weight.requires_grad
            and weight_quantizer is not None
            and weight_quantizer.frozen_params
        ):
            frozen_trainable.append(name)

    if len(frozen_trainable) > 0:
        logger.warning(
            f"{len(frozen_trainable)} trainable weight(s) sit behind a frozen weight quantizer (e.g. "
            f"'{frozen_trainable[0]}'). `ModelQuantizer.freeze` skips weight fake quantization in forward, so these "
            "weights train without fake quantization and are only quantized again at export. Call "
            "`ModelQuantizer.freeze` after training to train through the fake quantizers."
        )


class QATTrainer(Trainer):
    """
    HF ``Trainer`` for a model quantized with ``ModelQuantizer.quantize_model``. The loss is the model's own loss.

    What is trained:

    - The model weights, as in a regular fine-tuning (all the parameters with ``requires_grad=True``).
    - The scales and zero points configured as learned (``observer_cls=LearnedAffineObserver`` and ``qat_spec`` on a
      ``QTensorConfig``). The other scales and zero points keep the values set during calibration.

    The trainer neither quantizes nor freezes the model: call ``ModelQuantizer.quantize_model`` before training, and
    ``ModelQuantizer.freeze`` after training. A warning is logged if the model was frozen before training, because its
    weights would then train without fake quantization. For a walkthrough with examples, see
    :doc:`/pytorch/qat_qad`.

    The arguments are those of ``transformers.Trainer``, and are passed to it unchanged. All arguments are
    keyword-only.

    :param model: The model quantized with ``ModelQuantizer.quantize_model``.
    :param args: The ``TrainingArguments``. Default: ``TrainingArguments`` with ``output_dir="trainer_output"``.
    :param data_collator: Builds a batch from a list of ``train_dataset`` or ``eval_dataset`` elements.
    :param train_dataset: The training dataset.
    :param eval_dataset: The evaluation dataset, or a dict of named evaluation datasets.
    :param processing_class: The tokenizer or processor, saved with the checkpoints.
    :param model_init: Function that returns a new model, used instead of ``model`` (e.g. for hyperparameter search).
    :param compute_loss_func: Function ``(outputs, labels, num_items_in_batch)`` that returns the loss, used instead
        of the model's own loss.
    :param compute_metrics: Function that computes the evaluation metrics from an ``EvalPrediction``.
    :param callbacks: Callbacks added to the default ones.
    :param optimizers: The optimizer and learning rate scheduler. Default: built from ``args``.
    :param optimizer_cls_and_kwargs: The optimizer class and its arguments, used instead of ``args.optim``.
    :param preprocess_logits_for_metrics: Function applied to the logits at each evaluation step, before
        ``compute_metrics``.
    """

    def __init__(
        self,
        *,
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

        if self.model is not None:
            _warn_frozen_weight_quantizers(self.model)
