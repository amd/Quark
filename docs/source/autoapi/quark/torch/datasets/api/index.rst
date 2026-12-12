.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

PyTorch training datasets
=========================

Training data for quantization-aware training (QAT) and distillation (QAD) with :py:class:`~quark.torch.training.qat_trainer.QATTrainer` and :py:class:`~quark.torch.training.qad_trainer.QADTrainer`. A :py:class:`~quark.torch.datasets.PackedDataset` is what the trainers see: fixed-length windows of tokens, with ``input_ids`` and ``labels``. For an introduction to QAT and QAD, see :doc:`/pytorch/qat_qad`.

.. automodule:: quark.torch.datasets
   :members:
   :member-order: bysource
