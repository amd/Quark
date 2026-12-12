.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

PyTorch learned quantization parameters
=======================================

By default, quantization-aware training (QAT) and distillation (QAD) train the weights, and the scales and zero points
keep the values set during calibration. However, Quark can also train these values. To do so, set
:py:class:`~quark.torch.quantization.observer.LearnedAffineObserver` as the ``observer_cls`` of a ``QTensorConfig``,
and select what is learned with its ``qat_spec``, a :py:class:`~quark.torch.quantization.config.config.QATSpec`. See
:ref:`Learning the scales and zero points <qat-qad-learned-qparams>` for an example.

To train the learned scales and zero points with their own learning rate, put
:py:func:`~quark.torch.quantization.observer.get_learnable_qparams` in a separate parameter group of a custom
optimizer, and pass it to the trainer with ``optimizers=``.

.. autoclass:: quark.torch.quantization.observer.LearnedAffineObserver

.. autoclass:: quark.torch.quantization.config.type.ScaleParametrization
   :members:
   :member-order: bysource
   :undoc-members:

.. autofunction:: quark.torch.quantization.observer.get_learnable_qparams
