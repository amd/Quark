.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Introduction to imatrix Algorithm
=================================

.. _imatrix-overview:

1. imatrix Overview
-------------------

An **importance matrix (imatrix)** records, for every quantized linear layer of the model's decoder blocks, the mean squared input activation of each input channel, :math:`E[x_j^2]`, over the calibration data. When the quantizer chooses the scale of a group of weights, it minimizes the quantization error weighted by that importance, :math:`\sum_j E[x_j^2] (w_j - \hat{w}_j)^2`, so that the errors on the input channels which dominate the output of the layer count for more. No weight is updated and no scale is moved into another layer: imatrix only changes which scales are chosen.

This is the importance that llama.cpp uses to quantize GGUF models, and Quark reads and writes the imatrix files of llama.cpp. For details, refer to the
`imatrix tool of llama.cpp <https://github.com/ggml-org/llama.cpp/tree/master/tools/imatrix>`_.

----

.. _quark-imatrix-workflow:

2. Quark imatrix Workflow
-------------------------

imatrix consists of two algorithms, which run in the same ``quantize_model`` call or separately:

- **imatrix**

  The collector runs the calibration data through the model one decoder layer at a time and accumulates :math:`E[x^2]` at the input of every linear layer in those blocks that the configuration quantizes. It writes the result to ``output_path``. The model is not modified.

- **imatrix_apply**

  This algorithm loads an imatrix file, either one written by ``imatrix`` or a llama.cpp imatrix (GGUF or legacy ``.dat``), and hands each layer its entry. The weight observer of that layer then chooses the scales by the weighted error.

``imatrix`` must come before ``imatrix_apply``, and before any other algorithm, so that it measures the original model. ``imatrix_apply`` cannot be combined with another algorithm such as AWQ or GPTQ. For the GGUF block formats, GPTQ needs no imatrix: it weights the GGUF encoder by the diagonal of its own Hessian, which is the importance matrix of the same inputs, and propagates the error of each block to the later input channels. It encodes ``gguf_q4_0``, ``gguf_q4_1``, ``gguf_q5_0`` and ``gguf_q5_1`` without the weighting, because their weighted path also uses statistics of the whole row.

``imatrix_apply`` weights the scales of per-group integer weights (``int2``/``uint2``, ``int4``/``uint4``, ``int8``/``uint8``) and of MXFP4 and NVFP4 weights. Other weights, and all activations, are quantized as they are without imatrix.

On a Mixture-of-Experts model, each expert is collected and weighted on its own, and a llama.cpp imatrix holds one row per expert. Experts kept fused in one module (the GPTQ family with packed experts) are not supported: both algorithms raise an error on them.

----

.. _quark-imatrix-config:

3. Quark imatrix Config
-----------------------

For example (imatrix config for Llama3)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both algorithms run with their defaults, so a configuration is needed only to change one of these fields.

.. code-block:: json

   {
     "name": "imatrix",
     "model_decoder_layers": "model.layers",
     "output_path": "imatrix.safetensors"
   }

.. code-block:: json

   {
     "name": "imatrix_apply",
     "imatrix_path": "imatrix.safetensors"
   }

Field Descriptions
~~~~~~~~~~~~~~~~~~

``model_decoder_layers``
^^^^^^^^^^^^^^^^^^^^^^^^
- **Type**: ``string``
- **Description**: Path to decoder blocks (e.g., ``"model.layers"``). Use ``print(model)`` to locate them. ``imatrix`` infers it from the model when it is unset; on ``imatrix_apply`` it defaults to ``"model.layers"`` and maps the ``blk.N.*`` tensors of a llama.cpp imatrix onto decoder layer ``N``.

``output_path``
^^^^^^^^^^^^^^^
- **Type**: ``string``
- **Description**: Where ``imatrix`` writes the imatrix, as safetensors. Default: ``"imatrix.safetensors"``.

``min_rows``
^^^^^^^^^^^^
- **Type**: ``int``
- **Description**: A calibration batch with fewer tokens than this is not recorded, as llama.cpp skips such small batches. Default: ``16``.

``imatrix_path``
^^^^^^^^^^^^^^^^
- **Type**: ``string``
- **Description**: The file ``imatrix_apply`` loads: one written by ``imatrix``, or a llama.cpp imatrix (GGUF or legacy ``.dat``). Default: ``"imatrix.safetensors"``.

``require_all``
^^^^^^^^^^^^^^^
- **Type**: ``bool``
- **Description**: Raise an error when a weight that ``imatrix_apply`` would weight has no entry in the imatrix. When ``False``, such a weight is quantized without weighting. Default: ``False``.

----

.. _imatrix-code-call-example:

4. imatrix Code Call Example
----------------------------

This is a code snippet demonstrating imatrix quantization. Both algorithms run in one call, and the imatrix is also written to ``imatrix.safetensors``.

.. code-block:: python

   def quantize_model_pipeline(
       model: PreTrainedModel,
       calib_dataloader: DataLoader,
   ) -> PreTrainedModel:
       template = LLMTemplate.get(
           model_type=model.config.model_type
       )
       quant_config = template.get_config(scheme="uint4_wo_128", algorithm=["imatrix", "imatrix_apply"])
       quantizer = ModelQuantizer(quant_config)
       quantized_model: PreTrainedModel = quantizer.quantize_model(model, calib_dataloader)
       return quantized_model

To use an imatrix computed by llama.cpp, run ``imatrix_apply`` alone on its file, with ``ImatrixApplyConfig(imatrix_path="imatrix.gguf")``. In the other direction, ``export_llamacpp_imatrix`` writes an imatrix collected by Quark as a llama.cpp GGUF imatrix, for ``llama-quantize --imatrix``:

.. code-block:: python

   from quark.torch.algorithm.imatrix.io import export_llamacpp_imatrix

   not_mapped = export_llamacpp_imatrix("imatrix.safetensors", "imatrix.gguf")

It returns the modules that have no llama.cpp tensor name, such as Qwen3.5's ``linear_attn.out_proj``; they are
not written. Only the modules the collector recorded are written, so for ``llama-quantize`` collect with a
configuration that quantizes every linear. Both GGUF paths need the ``gguf`` package.
