.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Quantization-Aware Training (QAT) and Distillation (QAD)
========================================================

.. warning::

   Quantization-aware training and distillation are **experimental** features of AMD Quark for PyTorch. The
   ``quark.torch.training`` APIs and their defaults may change in a future release.

Quantization-aware training (QAT) and quantization-aware distillation (QAD) improve the accuracy of a quantized
model beyond what post-training quantization (PTQ) reaches, by training the quantized model with its quantizers in
the loop. This guide explains when to use them, how they work, and how to use them with AMD Quark, from API snippets
to a complete example and two hands-on tutorials.

PTQ quantizes a trained model in minutes, from a few hundred calibration samples, and for many models and formats it
is all you need. The more aggressive the format, though, the more accuracy PTQ can lose: 4-bit and lower weights,
4-bit activations, or small models with little redundancy are typical cases. A short training phase then lets the
quantized model learn to compensate for its quantization error.

AMD Quark provides two training methods, both built on the Hugging Face ``Trainer``:

* **Quantization-aware training (QAT)** fine-tunes the quantized model on its own loss, for example the next-token
  cross-entropy of a language model, with the quantizers in the loop.
  See :py:class:`~quark.torch.training.qat_trainer.QATTrainer`.
* **Quantization-aware distillation (QAD)** trains the quantized model (the *student*) to reproduce the outputs of
  the full-precision model (the *teacher*), usually the very model it was quantized from.
  See :py:class:`~quark.torch.training.qad_trainer.QADTrainer`.

Both start from the model produced by :py:meth:`ModelQuantizer.quantize_model
<quark.torch.quantization.api.ModelQuantizer.quantize_model>`, and both end with the usual
:py:meth:`ModelQuantizer.freeze <quark.torch.quantization.api.ModelQuantizer.freeze>` and
:py:func:`~quark.torch.export.api.export_safetensors`. The quantization format does not change, so the trained model
deploys exactly like a PTQ model, with the same inference speed and memory footprint.

.. figure:: ../_static/qat_qad/qat_qad_workflow.svg
   :align: center
   :width: 100%
   :alt: Workflow: quantize the model with PTQ, evaluate it, deploy it if it is accurate enough, otherwise recover
         the accuracy with QATTrainer or QADTrainer and evaluate again.

   QAT and QAD are a recovery step between PTQ and deployment, for the models that PTQ alone does not quantize
   accurately enough.

PTQ, QAT or QAD?
----------------

.. list-table::
   :header-rows: 1
   :widths: 16 28 28 28

   * -
     - PTQ
     - QAT
     - QAD
   * - What changes
     - Scales and zero points (and the weights, with algorithms such as GPTQ or AWQ)
     - The weights, and optionally the scales and zero points
     - The weights, and optionally the scales and zero points
   * - Training signal
     - None (calibration statistics)
     - The model's own loss on the training data
     - The outputs of the full-precision teacher
   * - Data
     - A few hundred unlabeled samples
     - Thousands of samples or more, with labels (the text itself for a language model)
     - Thousands of samples or more, no labels needed
   * - Cost
     - Minutes, inference only
     - A short fine-tuning run
     - A short fine-tuning run, plus a teacher forward pass at each step
   * - Best for
     - The first attempt, and formats with little error (FP8, INT8, MXFP8, ...)
     - Recovering accuracy, or fine-tuning the quantized model on a new task
     - Recovering as much of the original accuracy as possible

A good rule of thumb is to start with the best PTQ recipe you can (see :doc:`quark_torch_best_practices`), measure the
accuracy, and only then reach for QAT or QAD. Between the two, prefer **QAD for accuracy recovery**. The teacher gives
a far richer signal than the labels: a full probability distribution over the vocabulary for every token, instead of
a single correct token. It also keeps the student close to the behavior of the original model. This matters most for
models that went through supervised fine-tuning, RLHF or reasoning training on data that you do not have: QAT on
generic text would slowly pull such a model toward that text, while QAD keeps reproducing the original model.

How QAT works
-------------

QAT does not train in low precision. ``ModelQuantizer.quantize_model`` replaces the layers of the model (for example
``nn.Linear``) by quantized layers that hold **fake quantizers**. In the forward pass, a fake quantizer quantizes its
input tensor to the target format and immediately dequantizes it back to the original precision. The layer then
computes with values that carry exactly the rounding and clipping error of the quantized model, while the arithmetic
and the trained parameters remain in full precision. This is why QAT runs on any GPU, whatever the target format.

.. figure:: ../_static/qat_qad/fake_quantization_ste.svg
   :align: center
   :width: 100%
   :alt: The full-precision weights W go through a fake quantizer (quantize then dequantize) to give W hat, which is
         used by the layer. In the backward pass, the gradient with respect to W hat is passed straight through to W.

   During QAT the loss sees the quantization error, and the optimizer updates the full-precision weights.

Rounding is a staircase: its derivative is zero almost everywhere, which would stop any gradient. QAT uses the
**straight-through estimator** (STE): in the backward pass, the fake quantizer behaves as the identity, and passes
the gradient through unchanged. The gradients therefore reach the full-precision weights, the optimizer updates
them, and the next forward pass quantizes the updated weights. Step after step, the weights move to values that
quantize well for the task.

.. figure:: ../_static/qat_qad/quantizer_staircase.svg
   :align: center
   :width: 60%
   :alt: A 3-bit quantizer is a staircase in the forward pass, and the identity in the backward pass.

   The forward pass rounds and clips. The backward pass pretends that the quantizer is the identity.

The values that the quantizer clips do not change the forward pass when they move, so their true gradient is zero.
With ``QTensorConfig(clipped_ste=True)``, the STE of the integer per-tensor and per-channel quantizers zeroes their
gradient too, which prevents them from drifting further out of the range.

By default, the scales and zero points keep the values computed by the PTQ calibration, and only the weights are
trained. Quark can also **learn the scales and zero points** with the weights, with the learned-step-size approach
of `LSQ <https://arxiv.org/abs/1902.08153>`__. Each channel or group then finds its own trade-off between clipping
error and rounding error, which helps most at low bit widths. See :ref:`qat-qad-learned-qparams`.

How QAD works
-------------

QAD is QAT with a different loss. At every step the same batch goes through the full-precision teacher, without
gradients, and through the fake-quantized student. The loss measures how far the next-token distribution of the
student is from the one of the teacher, and its gradient flows back into the student only.

.. figure:: ../_static/qat_qad/qad_teacher_student.svg
   :align: center
   :width: 100%
   :alt: The batch goes through the frozen full-precision teacher and the quantized student. The distillation loss
         compares their softmax outputs, and the gradients flow into the student only.

   QAD: the student learns to reproduce the output distribution of the teacher.

The default loss is the KL divergence between the distributions of the teacher and the student at a softmax
temperature :math:`T`, averaged over the tokens of the batch:

.. math::

   \mathcal{L}_\mathrm{KD} = T^2 \, \mathrm{KL}\left(
       \mathrm{softmax}\left(\frac{z_\mathrm{teacher}}{T}\right) \,\middle\|\,
       \mathrm{softmax}\left(\frac{z_\mathrm{student}}{T}\right)
   \right)

where :math:`z` are the logits. A temperature above 1 softens both distributions, so the student also learns how
the teacher ranks the unlikely tokens, and the factor :math:`T^2` keeps the gradients on the same scale whatever the
temperature. The loss can be mixed with the student's own loss on the labels with ``kd_alpha``:

.. math::

   \mathcal{L} = \alpha_\mathrm{kd} \, \mathcal{L}_\mathrm{KD} + (1 - \alpha_\mathrm{kd}) \, \mathcal{L}_\mathrm{model}

The default ``kd_alpha=1.0`` is pure distillation, which needs no labels at all: any text that exercises the model
is good training data.

Highlights
----------

* **A drop-in Hugging Face Trainer.** :py:class:`~quark.torch.training.qat_trainer.QATTrainer` and
  :py:class:`~quark.torch.training.qad_trainer.QADTrainer` are subclasses of ``transformers.Trainer`` with the same
  arguments. ``TrainingArguments``, gradient accumulation, mixed precision, gradient checkpointing, DDP and FSDP,
  callbacks, logging and checkpointing all work as usual.
* **Your Quark quantization configuration.** The trainers do not quantize: they train the model quantized by
  ``ModelQuantizer`` with your ``QConfig``, for example integer weights per tensor, channel or group, quantized
  activations, or FP8. The model to train is exactly the one that PTQ would deploy, and ``clipped_ste=True`` on a
  ``QTensorConfig`` selects the clipped straight-through estimator.
* **Learned scales and zero points.** Set
  :py:class:`~quark.torch.quantization.observer.LearnedAffineObserver` and
  :py:class:`~quark.torch.quantization.config.config.QATSpec` on a ``QTensorConfig`` to train the scale and / or the
  zero point per tensor, channel or group, initialized by calibration, in ``log`` or ``linear``
  :py:class:`~quark.torch.quantization.config.type.ScaleParametrization`.
  :py:func:`~quark.torch.quantization.observer.get_learnable_qparams` collects them for their own optimizer
  parameter group.
* **Built-in distillation losses.** Forward KL averaged over the tokens (``KDLoss.KL``) or over the sequences
  (``KDLoss.KL_BATCHMEAN``), and the symmetric, bounded Jensen-Shannon divergence (``KDLoss.JSD``), all with a
  temperature. A custom loss, for example on the hidden states, subclasses
  :py:class:`~quark.torch.training.losses.QADLoss`. See :doc:`../autoapi/quark/torch/training/api/losses/index`.
* **A teacher that stays out of the way.** The teacher is put in eval mode and frozen, it is not registered as a
  submodule of the student and not saved in the checkpoints, and its outputs are moved to the device of the student.
* **Training data included.** :doc:`quark.torch.datasets <../autoapi/quark/torch/datasets/api/index>` packs general
  text (``Pile``, ``WikiText``, ``SlimPajama``) and a registry of tasks (math, QA, ...) into fixed-length training
  windows, and mixes them by weight, for example with ``MixtureDataset.for_distillation``.
* **The same deployment path as PTQ.** ``ModelQuantizer.freeze`` bakes the trained weights (and learned scales and
  zero points) into the quantized model, which ``export_safetensors`` exports for vLLM, SGLang and the other Quark
  deployment targets.

The API at a glance
-------------------

1. Quantize the model
~~~~~~~~~~~~~~~~~~~~~

QAT and QAD start from a quantized model, exactly as PTQ produces it. Here the weights of all the linear layers
except ``lm_head`` are quantized to int4, with one scale per output channel. Weight-only quantization needs no
calibration data. With static activation quantization, also pass a calibration dataloader to ``quantize_model``.

.. code-block:: python

   import copy

   import torch
   from transformers import AutoModelForCausalLM, AutoTokenizer

   from quark.torch import ModelQuantizer
   from quark.torch.quantization import Int4PerChannelSpec, QConfig, QLayerConfig

   tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
   # Train in float32: the checkpoint is stored in float16, which is too coarse for training.
   model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m", dtype=torch.float32).to("cuda")

   weight_spec = Int4PerChannelSpec(ch_axis=0).to_quantization_spec()
   quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec), exclude=["lm_head"])
   # The student is a quantized copy, the full-precision model is kept as the QAD teacher.
   student = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(model))

2. Train it with QAT ...
~~~~~~~~~~~~~~~~~~~~~~~~

:py:class:`~quark.torch.training.qat_trainer.QATTrainer` takes the arguments of ``transformers.Trainer``. Use a small
learning rate: the model is already good, it only needs to adapt to its quantization error.

.. code-block:: python

   from transformers import TrainingArguments, default_data_collator

   from quark.torch.datasets import PackedDataset, Pile
   from quark.torch.training import QATTrainer

   # 2048 windows of 512 tokens of general text, with `labels` for the causal LM loss.
   train_ds = PackedDataset.from_source(tokenizer, Pile(max_raw=2000), seq_len=512, max_samples=2048)

   args = TrainingArguments(
       output_dir="qat_output",
       max_steps=300,
       per_device_train_batch_size=8,
       learning_rate=2e-5,
       lr_scheduler_type="cosine",
       warmup_steps=30,
       save_strategy="no",
   )
   trainer = QATTrainer(model=student, args=args, train_dataset=train_ds, data_collator=default_data_collator)
   trainer.train()

3. ... or with QAD
~~~~~~~~~~~~~~~~~~

:py:class:`~quark.torch.training.qad_trainer.QADTrainer` adds the teacher and the distillation loss. The teacher is
the full-precision model: put it on the device before training, the trainer does not move it. The trainer also
freezes the teacher in place, so make the copies of the model that you want to train before, or call
``requires_grad_(True)`` on them.

.. code-block:: python

   from quark.torch.training import KDLoss, QADTrainer

   trainer = QADTrainer(
       model=student,
       teacher_model=model,
       loss_fn=KDLoss.KL,  # or KDLoss.JSD, KDLoss.KL_BATCHMEAN, or a QADLoss
       temperature=1.0,
       kd_alpha=1.0,  # pure distillation: the dataset needs no labels
       args=args,
       train_dataset=train_ds,
       data_collator=default_data_collator,
   )
   trainer.train()

4. Freeze and export
~~~~~~~~~~~~~~~~~~~~

Freeze the model **after** training: ``freeze`` replaces the fake quantizers by their frozen version and stores the
fake-quantized weights in the model. The frozen model is evaluated and exported like any PTQ model.

.. code-block:: python

   from quark.torch import export_safetensors

   student = ModelQuantizer.freeze(trainer.model)
   export_safetensors(student, output_dir="opt-125m-w4-qad")
   tokenizer.save_pretrained("opt-125m-w4-qad")

.. _qat-qad-learned-qparams:

Learning the scales and zero points
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To train the quantization parameters too, set a learned observer and a
:py:class:`~quark.torch.quantization.config.config.QATSpec` on the ``QTensorConfig``. The scales are initialized by
the same min/max calibration as PTQ, so the model is the PTQ model until the first training step. The learned
parameters usually want a larger learning rate than the weights:
:py:func:`~quark.torch.quantization.observer.get_learnable_qparams` returns them, to put them in their own parameter
group.

.. code-block:: python

   import dataclasses

   import torch

   from quark.torch.quantization.config.config import QATSpec
   from quark.torch.quantization.observer import LearnedAffineObserver, get_learnable_qparams

   weight_spec = dataclasses.replace(
       Int4PerChannelSpec(ch_axis=0).to_quantization_spec(),
       observer_cls=LearnedAffineObserver,
       qat_spec=QATSpec(learn_scale=True),  # learn_zero_point=True for an asymmetric grid
   )
   quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec), exclude=["lm_head"])
   student = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(model))

   qparams = get_learnable_qparams(student)
   qparam_ids = {id(p) for p in qparams}
   weights = [p for p in student.parameters() if p.requires_grad and id(p) not in qparam_ids]
   optimizer = torch.optim.AdamW([{"params": weights, "lr": 2e-5}, {"params": qparams, "lr": 1e-3}])

   trainer = QATTrainer(model=student, args=args, train_dataset=train_ds, data_collator=default_data_collator,
                        optimizers=(optimizer, None))

Writing a custom distillation loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A distillation loss is a :py:class:`~quark.torch.training.losses.QADLoss`: a callable that receives the outputs of
the student and of the teacher, and the batch. For example, a KL divergence that ignores the padding tokens:

.. code-block:: python

   import torch.nn.functional as F

   from quark.torch.training import QADLoss

   class PaddingMaskedKLLoss(QADLoss):
       def __call__(self, student_outputs, teacher_outputs, inputs):
           mask = inputs["attention_mask"].bool()
           log_p_student = F.log_softmax(student_outputs["logits"][mask], dim=-1)
           log_p_teacher = F.log_softmax(teacher_outputs["logits"][mask], dim=-1)
           return F.kl_div(log_p_student, log_p_teacher, log_target=True, reduction="batchmean")

   trainer = QADTrainer(model=student, teacher_model=model, loss_fn=PaddingMaskedKLLoss(), args=args,
                        train_dataset=train_ds, data_collator=default_data_collator)

Overthinking
~~~~~~~~~~~~

Low-bit quantization can make a reasoning model spend more tokens on hesitation. Overthinking QAD keeps the quantized
student and trains it with ``QADTrainer`` against a frozen full-precision teacher whose hesitation logits are lowered
by a constant ``strength``, and against a frozen copy of the quantized student taken before training (the anchor).
The loss is the token-average KL toward the penalized teacher, the same KL toward the anchor, and the next-token
cross-entropy on short correct traces. The bias lives only inside the loss. The exported checkpoint is the student.

Keep ``kd_alpha=1.0``. The cross-entropy term lives in
:py:class:`~quark.torch.training.overthinking.OverthinkingLoss`, and a smaller ``kd_alpha`` would add the model's own
loss a second time. The weights used for the int3 and int4 students (``0.4``, ``0.6``, ``0.2``) are a starting point;
choose ``strength`` and the three weights on development data.

.. code-block:: python

   import copy

   from quark.torch import ModelQuantizer, export_safetensors
   from quark.torch.training import OverthinkingLoss, QADTrainer, resolve_hesitation_token_ids

   # student = ModelQuantizer(...).quantize_model(...)
   # teacher = the frozen full-precision base model
   token_ids = resolve_hesitation_token_ids(tokenizer)
   anchor = copy.deepcopy(student).requires_grad_(False).eval()
   trainer = QADTrainer(
       model=student,
       teacher_model=teacher,
       loss_fn=OverthinkingLoss(
           token_ids,
           strength=0.3,
           anchor=anchor,
           teacher_kl_weight=0.4,
           anchor_kl_weight=0.6,
           ce_weight=0.2,
       ),
       kd_alpha=1.0,
       args=args,
       train_dataset=train_ds,
   )
   trainer.train()
   student = ModelQuantizer.freeze(trainer.model)
   export_safetensors(student, output_dir="overthinking_qad_export")

A walkthrough on a 1.5B student, with the 27B int3 and int4 settings, is
:doc:`../tutorials/torch/llm_overthinking_qad/overthinking_qad_tutorial`.

A complete example
------------------

The script below quantizes the weights of `OPT-125M <https://huggingface.co/facebook/opt-125m>`__ to int4 per
channel, measures the perplexity of the full-precision and of the PTQ model on WikiText-2, recovers the accuracy
with QAD on general text from the Pile, and exports the result. It runs in a few minutes on a single GPU.

.. code-block:: python

   import copy
   import math

   import torch
   from torch.utils.data import DataLoader
   from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, default_data_collator

   from quark.torch import ModelQuantizer, export_safetensors
   from quark.torch.datasets import PackedDataset, Pile, WikiText
   from quark.torch.quantization import Int4PerChannelSpec, QConfig, QLayerConfig
   from quark.torch.training import KDLoss, QADTrainer

   model_id = "facebook/opt-125m"
   device = "cuda" if torch.cuda.is_available() else "cpu"
   torch.manual_seed(0)

   tokenizer = AutoTokenizer.from_pretrained(model_id)
   train_ds = PackedDataset.from_source(tokenizer, Pile(max_raw=2000), seq_len=512, max_samples=2400)
   eval_ds = PackedDataset.from_source(tokenizer, WikiText("test"), seq_len=512)


   @torch.no_grad()
   def perplexity(model: torch.nn.Module) -> float:
       model.eval()
       losses = []
       for batch in DataLoader(eval_ds, batch_size=8, collate_fn=default_data_collator):
           losses.append(model(**{k: v.to(device) for k, v in batch.items()}).loss)
       return math.exp(torch.stack(losses).mean().item())


   # The full-precision model is the teacher, loaded in float32 (the checkpoint is stored in float16).
   teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device)

   # 1. PTQ: int4 weights with one scale per output channel, lm_head in full precision.
   weight_spec = Int4PerChannelSpec(ch_axis=0).to_quantization_spec()
   quant_config = QConfig(global_quant_config=QLayerConfig(weight=weight_spec), exclude=["lm_head"])
   student = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(teacher))
   print(f"Perplexity: full precision {perplexity(teacher):.2f}, PTQ {perplexity(student):.2f}")

   # 2. QAD: the student learns to reproduce the next-token distribution of the teacher.
   args = TrainingArguments(
       output_dir="qad_output",
       max_steps=300,
       per_device_train_batch_size=8,
       learning_rate=2e-5,
       lr_scheduler_type="cosine",
       warmup_steps=30,
       logging_steps=25,
       save_strategy="no",
       report_to="none",
   )
   trainer = QADTrainer(
       model=student,
       teacher_model=teacher,
       loss_fn=KDLoss.KL,
       args=args,
       train_dataset=train_ds,
       data_collator=default_data_collator,
   )
   trainer.train()

   # 3. Freeze, evaluate and export the quantized model.
   student = ModelQuantizer.freeze(trainer.model)
   print(f"Perplexity after QAD: {perplexity(student):.2f}")
   export_safetensors(student, output_dir="opt-125m-w4-qad")
   tokenizer.save_pretrained("opt-125m-w4-qad")

Tutorials
---------

Two hands-on notebooks walk through these ideas on OPT-125M, with explanations, plots and measurements at every step.
They are intentionally small, and run in a few minutes on a single GPU. A third notebook trains overthinking QAD on a
1.5B student.

* :doc:`../tutorials/torch/llm_qat_qad/llm_qat_tutorial`: see the accuracy drop of int4 PTQ, recover it with
  ``QATTrainer``, learn the scales with ``LearnedAffineObserver``, then freeze and export the model.
* :doc:`../tutorials/torch/llm_qat_qad/llm_qad_tutorial`: compare the predictions of the PTQ student with those of its
  teacher, distill the teacher with ``QADTrainer``, and compare QAD with QAT for the same training budget.
* :doc:`../tutorials/torch/llm_overthinking_qad/overthinking_qad_tutorial`: train a quantized student against a
  penalized full-precision teacher and a frozen quantized anchor, then freeze and export.

Practical tips
--------------

* **Start from the best PTQ model.** QAT and QAD fine-tune the PTQ model, so a better starting point converges
  faster. Evaluate the full-precision and PTQ models first: they bound what training can recover.
* **Keep the trained weights in float32.** ``from_pretrained`` loads a model in the dtype of its checkpoint, often
  float16 or bfloat16, and training in pure float16 quickly overflows. Load the model to train with
  ``dtype=torch.float32``.
* **Use a small learning rate and a short schedule.** Typically 1e-5 to 5e-5 for the weights, with a short warmup and
  a decay. A large learning rate degrades the model faster than the quantization error does. Learned scales and zero
  points take a learning rate 10 to 100 times larger.
* **Train on data close to the original training data.** For a base language model, general web text works well.
  For an instruction-tuned or reasoning model, use prompts and responses of the same kind, or better, generate them
  with the full-precision model. A few million tokens often recover most of the accuracy.
* **Watch out for the training domain with QAT.** QAT also adapts the model to its training data. Evaluate on held-out
  data from a different source, and prefer QAD when the goal is to preserve the general behavior of the model.
* **Mind the memory.** QAD holds the teacher next to the student, its gradients and the optimizer state, and the
  logits of both models: reduce the batch size or the sequence length, use gradient checkpointing, or shard the
  student with FSDP for large models.
* **Freeze after training, never before.** A frozen model trains without fake quantization, and ``QATTrainer`` logs a
  warning when it detects it.

API reference
-------------

* :doc:`../autoapi/quark/torch/training/api/index`: ``QATTrainer`` and ``QADTrainer``.
* :doc:`../autoapi/quark/torch/training/api/losses/index`: the distillation losses.
* :doc:`../autoapi/quark/torch/training/api/learned_qparams/index`: learned scales and zero points.
* :doc:`../autoapi/quark/torch/datasets/api/index`: training datasets.
* :py:class:`~quark.torch.quantization.config.config.QATSpec`, in the
  :doc:`quantizer configuration <../autoapi/quark/torch/quantization/config/config/index>`.

Further reading
---------------

* Esser et al., `Learned Step Size Quantization <https://arxiv.org/abs/1902.08153>`__, ICLR 2020.
* Hinton et al., `Distilling the Knowledge in a Neural Network <https://arxiv.org/abs/1503.02531>`__, 2015.
* Bengio et al., `Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation
  <https://arxiv.org/abs/1308.3432>`__, 2013 (the straight-through estimator).
* Liu et al., `LLM-QAT: Data-Free Quantization Aware Training for Large Language Models
  <https://arxiv.org/abs/2305.17888>`__, 2023.
