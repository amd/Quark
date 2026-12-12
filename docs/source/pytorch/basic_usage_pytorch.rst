.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

AMD Quark for PyTorch
=====================

The :doc:`Getting started with AMD Quark <../basic_usage>` guide provides a general overview of the quantization process, irrespective of specific hardware or deep learning frameworks. This page details the features supported by the Quark PyTorch Quantizer and explains how to use it to quantize PyTorch models.

Basic Example
-------------

This example shows a basic use case on how to quantize the ``opt-125m`` model with the ``int8`` data type for ``symmetric`` ``per tensor`` ``weight-only`` quantization. We are following the :ref:`basic quantization steps from the Getting Started page <basic-usage-quantization-steps>`.

1. Load the original floating-point model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We will use `Transformers <https://huggingface.co/docs/transformers/en/index>`_, from Hugging Face, to fetch the model.

.. code-block:: bash

   pip install transformers

We start by specifying the model we want to quantize. For this PyTorch example, we instantiate the model through Hugging Face API:

.. code-block:: python

   from transformers import AutoModelForCausalLM, AutoTokenizer
   model = AutoModelForCausalLM.from_pretrained("facebook/opt-125m", torch_dtype="auto")
   model.eval()
   tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

2. (Optional) Define the data loader for calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The requirements of data loader are divided into two categories:

**DataLoader not required**

* Weight-only quantization (if advanced algorithms like AWQ are not used).
* Weight and activation dynamic quantization (if advanced algorithms like AWQ are not used).
* Advanced algorithms: Rotation.

**DataLoader required**

* Weight and activation static quantization.
* Advanced algorithms: SmoothQuant, imatrix, AWQ, GPTQ and Qronos.

.. code-block:: python

   from torch.utils.data import DataLoader
   text = "Hello, how are you?"
   tokenized_outputs = tokenizer(text, return_tensors="pt")
   calib_dataloader = DataLoader(tokenized_outputs['input_ids'])

Refer to :doc:`Adding Calibration Datasets <calibration_datasets>` to learn more about how to use calibration datasets efficiently.

3. Set the quantization configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Quark for PyTorch provides two main approaches for configuring quantization:

3.1. General Configuration (All Models)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This approach provides a granular API to handle diverse quantization scenarios and is applicable to any PyTorch model. The example below demonstrates the granular API approach.

.. code-block:: python

   from quark.torch.quantization.config.type import Dtype, ScaleType, RoundType, QSchemeType
   from quark.torch.quantization.config.config import QConfig, QLayerConfig
   from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver
   from quark.torch.quantization import Int8PerTensorSpec
   DEFAULT_INT8_PER_TENSOR_SYM_SPEC = Int8PerTensorSpec(observer_method="min_max",
                                         symmetric=True,
                                         scale_type="float",
                                         round_method="half_even",
                                         is_dynamic=False).to_quantization_spec()

   DEFAULT_W_INT8_PER_TENSOR_CONFIG = QLayerConfig(weight=DEFAULT_INT8_PER_TENSOR_SYM_SPEC)
   quant_config = QConfig(global_quant_config=DEFAULT_W_INT8_PER_TENSOR_CONFIG)

3.2. LLM Template Configuration (Large Language Models)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For Large Language Models, Quark provides a simplified configuration approach using the :py:class:`.LLMTemplate` class. This method is specifically optimized for LLM architectures and provides pre-defined configurations for popular models.

.. code-block:: python

   from quark.torch import LLMTemplate
   # Get the template for your model type
   template = LLMTemplate.get("llama")
   quant_config = template.get_config(scheme="fp8", kv_cache_scheme="fp8")

4. Quantize the model
~~~~~~~~~~~~~~~~~~~~~

Once the model, input data, and quantization configuration are ready, quantizing the model is straightforward, as shown below:

.. code-block:: python

   from quark.torch import ModelQuantizer
   quantizer = ModelQuantizer(quant_config)
   quant_model = quantizer.quantize_model(model, calib_dataloader)

5. (Optional) Export the quantized model to other formats for deployment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exporting a model is only needed when users want to deploy models in another Deep Learning framework, such as Hugging Face safetensors, ONNX, etc.

.. code-block:: python

    from quark.torch import export_safetensors
    export_safetensors(
        model=quant_model,
        output_dir="./export_safetensors/"
    )

Further reading
---------------

* Quantized models can be evaluated to compare its performance with the original model. Learn more on :doc:`Model Evaluation <example_quark_torch_llm_eval>`.
* For more detailed information, see the section on :ref:`Advanced AMD Quark Features for PyTorch <advanced-quark-features-pytorch>`.
