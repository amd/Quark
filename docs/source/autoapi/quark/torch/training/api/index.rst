.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

PyTorch QAT and QAD training
============================

Trainers for models quantized with :py:class:`quark.torch.quantization.api.ModelQuantizer`: quantization-aware training (QAT) with :py:class:`.QATTrainer`, and quantization-aware distillation (QAD) with :py:class:`.QADTrainer`. The distillation losses of :py:class:`.QADTrainer` are documented in :doc:`PyTorch QAD losses <losses/index>`, the learned scales and zero points in :doc:`PyTorch learned quantization parameters <learned_qparams/index>`, and the training datasets in :doc:`PyTorch training datasets <../../datasets/api/index>`.

For an introduction to QAT and QAD, with diagrams, examples and tutorials, see :doc:`/pytorch/qat_qad`.

.. automodule:: quark.torch.training.qat_trainer
   :members:
   :member-order: bysource

.. automodule:: quark.torch.training.qad_trainer
   :members:
   :member-order: bysource

.. automodule:: quark.torch.training.overthinking
   :members:
   :member-order: bysource
