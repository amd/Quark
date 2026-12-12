.. Copyright (C) 2024, Advanced Micro Devices, Inc. All rights reserved.

Best Practices for Post-Training Quantization (PTQ)
===================================================

.. note::

    In this documentation, **AMD Quark** is sometimes referred to simply as **"Quark"** for ease of reference. When you encounter the term "Quark" without the "AMD" prefix, it specifically refers to the AMD Quark quantizer unless otherwise stated. Please do not confuse it with other products or technologies that share the name "Quark."

This topic outlines best practices for Post-Training Quantization (PTQ) in AMD Quark PyTorch. It provides guidance on fine-tuning your quantization strategy to address accuracy degradation issues. The model ``meta-llama/Llama-3.1-8B-Instruct`` and code files from ``Quark/examples/torch/language_modeling/llm_ptq`` are used as an example to demonstrate the methodology in the following image.


.. figure:: ../_static/best_practice.png
   :align: center
   :width: 85%

   **Figure 1. Best Practices for AMD Quark Torch Quantization**

Exclude Outlier Layers
----------------------

Outlier layers can significantly degrade accuracy during quantization. Excluding these layers can enhance the performance of the quantized model. In AMD Quark, you can exclude specific layers using the following commands:

.. code-block:: bash

   cd Quark/examples/torch/language_modeling/llm_ptq/
   exclude_layers="*lm_head *layers.0.mlp.down_proj"
   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme fp8 \
                             --exclude_layers $exclude_layers \

Apply Quantization Algorithms
-----------------------------

AMD Quark supports various quantization algorithms specifically designed for Large Language Models (LLMs). You can experiment with the following algorithms to enhance accuracy:

- **AWQ (Activation-aware Weight Quantization)**

AWQ determines optimal scaling factors for smooth through grid search and is widely used in low-bit weight-only quantization (for example, W4 quantization with group size 128). The algorithm can be used in the following command:


.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme uint4_wo_128 \
                             --dataset pileval_for_awq_benchmark \
                             --quant_algo awq

- **GPTQ**

This method is primarily used for low-bit weight-only quantization (for example, W4/W3 per-channel). It quantizes weights column by column, minimizing second-order approximation errors.

.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme uint4_wo_128 \
                             --dataset wikitext_for_gptq_benchmark \
                             --quant_algo gptq

- **imatrix**

This method weights the quantization error of each weight by the mean squared activation of its input channel, the importance matrix of llama.cpp, when the scales are chosen. It updates no weights, and applies to per-group integer weights and to MXFP4 and NVFP4 weights. The collector writes ``imatrix.safetensors`` in the working directory, which the second algorithm then reads.

.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme uint4_wo_128 \
                             --quant_algo imatrix,imatrix_apply

- **SmoothQuant**

SmoothQuant reduces activation outliers by shifting the quantization challenge from activations to weights. The parameter :math:`\alpha` controls the degree of merging. If you find the accuracy is not good after using SmoothQuant, consider fine-tuning the value of :math:`\alpha` in ``./models/llama/smooth_config.json``.

.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme int8 \
                             --quant_algo smoothquant

- **AutoSmoothQuant**

AutoSmoothQuant enhances SmoothQuant by automatically selecting the optimal :math:`\alpha` values for each layer, guided by the Mean Squared Error (MSE) loss across blocks.

.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme int8 \
                             --dataset pileval_for_awq_benchmark \
                             --quant_algo autosmoothquant

- **Rotation**

QuaRot employs an online Hadamard transform in its algorithm, requiring kernel support for hardware deployment. Inspired by QuaRot and QServer, AMD Quark introduces the "Rotation" method, which by default only applies the fused ``R1`` rotation, requiring no specific kernel for deployment.

This default behavior can be configured and largely modified according to the :py:class:`.RotationConfig`.

.. code-block:: bash

   python3 quantize_quark.py --model_dir meta-llama/Llama-3.1-8B-Instruct \
                             --quant_scheme int8 \
                             --quant_algo rotation

- **Local-Hessian**

Local-Hessian chooses the scale of each NVFP4 (16-weight) or MXFP4 (32-weight) block by minimizing the Hessian-weighted error of the layer *output* on calibration data, instead of the weight error. NVFP4 searches all 126 positive FP8 E4M3 block scales; MXFP4 picks among 0.5x, 1x, and 2x the default max E8M0 scale. The quantized format and the deployment path are unchanged, and there is no runtime cost. The algorithm follows `NVIDIA Model Optimizer's Local-Hessian <https://nvidia.github.io/Model-Optimizer/announcements/20260909-local-hessian.html>`_.

.. code-block:: bash

   python3 quantize_quark.py --model_dir Qwen/Qwen3.5-9B \
                             --quant_scheme mxfp4 \
                             --quant_algo local_hessian

Local-Hessian can run on its own or be composed in series with a following algorithm. The supported composition is MXFP4 Local-Hessian followed by GPTQ, with GPTQ ``static_groups=True`` and Local-Hessian ``debug=False``. Composing Local-Hessian with GPTQ is rejected for NVFP4. Only dense linear layers with static NVFP4 or MXFP4 weights in the eager flow are calibrated. Fused and batched expert weights are not supported.

Try Different Quantization Schemes
----------------------------------

Experimenting with various quantization schemes can help improve accuracy. But keep in mind that how to select an appropriate scheme depends on your specific requirements and hardware constraints.

**Key Quantization Schemes:**

- **Weight-only vs. Weight-Activation Quantization:** Activation quantization might lead to significant accuracy drop while weight-only quantization with extremely low bit-width might yield better results.

- **Quantization Granularity:**

   - Weight quantization: Options include per-tensor, per-channel, or per-group quantization.

   - Activation quantization: Options include per-tensor or per-token quantization.

- **Dynamic vs. Static Quantization:** For activation quantization, dynamic quantization often results in better accuracy than static quantization.

- **Symmetric vs. Asymmetric:** Try experimenting with symmetric or asymmetric quantization based on the model's sensitivity to signed or unsigned values.

- **Data Types (Dtypes):** AMD Quark supports several data types, including INT3, INT4, INT8, FP8, MX-FPX, FP16, and BFloat16. Choose the proper data type that best balances accuracy and efficiency for your model.

- **KV Cache Quantization:** Skipping KV cache quantization typically results in better performance. Applying this approach to the entire KV cache or specific parts of it might lead to better accuracy.

If accuracy issues persist after applying the above methods, consider trying :doc:`AMD Quark's debug tool <debug>` to identify outlier layers and exclude them from quantization.

Try QAT
-------

Quantization-Aware Training (QAT) often delivers superior performance compared to PTQ. Consider using the AMD Quark QAT method, as shown in :doc:`Language Model QAT <example_quark_torch_llm_qat>`.
