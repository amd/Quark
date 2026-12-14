.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Language Model Post Training Quantization (PTQ) Using Quark
===========================================================

.. note::

   For information on accessing Quark PyTorch examples, refer to :doc:`Accessing PyTorch Examples <pytorch_examples>`.
   This example and the relevant files are available at ``/torch/language_modeling/llm_ptq``.

This document provides examples of post training quantizing (PTQ) and exporting the language models (such as OPT and Llama) using Quark. For evaluation of quantized model, refer to :doc:`Model Evaluation <example_quark_torch_llm_eval>`.

Supported Models
----------------

.. list-table:: Supported Models
   :widths: 35 8 8 8 8 8 10 10 8
   :header-rows: 1

   * - Model Name
     - FP8①
     - INT②
     - MX③
     - AWQ④
     - GPTQ⑤
     - SmoothQuant
     - AutoSmoothQuant
     - Rotation
   * - meta-llama/Llama-3-\*B(-Instruct)
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
   * - meta-llama/Llama-3.1-\*B(-Instruct)
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
   * - meta-llama/Llama-3.2-\*B(-Instruct)
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
   * - meta-llama/Llama-3.2-\*B-Vision(-Instruct) ⑦
     - ✓
     - ✓
     -
     -
     -
     -
     -
     -
   * - meta-llama/Llama-4-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     - ✓
     -
   * - EleutherAI/gpt-j-6b
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - THUDM/chatglm3-6b
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - Qwen/Qwen2-\*
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - Qwen/Qwen3-\*
     - ✓
     - ✓
     -
     -
     -
     -
     -
     -
   * - Qwen/Qwen3-MoE-\*
     - ✓
     - ✓
     -
     -
     -
     -
     - ✓
     -
   * - microsoft/phi-2
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - microsoft/Phi-3-mini-\*k-instruct
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - microsoft/Phi-3.5-mini-instruct
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - mistralai/Mistral-7B-v0.1
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     - ✓
     -
     -
   * - mistralai/Mixtral-8x7B-v0.1
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     - ✓
     -
   * - hpcai-tech/grok-1
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     -
     -
   * - google/gemma-2-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     -
     -
   * - google/gemma-3-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     -
     -
   * - allenai/OLMo-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     -
     -
   * - deepseek-ai/deepseek-moe-16b-chat
     - ✓
     -
     -
     -
     - ✓
     -
     -
     -
   * - deepseek-ai/DeepSeek-V2-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     - ✓
     -
   * - deepseek-ai/DeepSeek-V3
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     - ✓
     -
   * - CohereForAI/c4ai-command-r-\*
     - ✓
     -
     -
     -
     -
     - ✓
     -
     -
   * - databricks/dbrx-instruct
     - ✓
     -
     -
     -
     -
     -
     -
     -
   * - ibm-granite/granite-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     - ✓
     -
   * - openai/gpt-oss-\*
     - ✓
     - ✓
     -
     - ✓
     - ✓
     - ✓
     -
     -
   * - AMD/Instella-\*
     - ✓
     - ✓
     -
     - ✓
     -
     -
     -
     -
   * - Qwen/Qwen3-VL-MoE-\*
     - ✓
     - ✓
     -
     -
     -
     -
     -
     -
   * - moonshotai/Kimi-K2.5-\*
     -
     -
     - ✓
     -
     -
     -
     -
     -
   * - moonshotai/Kimi-K2-Instruct-\*
     -
     -
     - ✓
     -
     -
     -
     -
     -
   * - moonshotai/Kimi-K2-Thinking-\*
     -
     -
     - ✓
     -
     -
     -
     -
     -
   * - deepseek-ai/DeepSeek-V3.2-\*
     -
     -
     - ✓
     -
     -
     -
     -
     -
   * - deepseek-ai/DeepSeek-V4-Flash
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - deepseek-ai/DeepSeek-V4-Pro
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - zai-org/GLM-5
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - zai-org/GLM-5.1
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - zai-org/GLM-5.2
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - MiniMaxAI/MiniMax-M2.1
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - MiniMaxAI/MiniMax-M2.5
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - MiniMaxAI/MiniMax-M2.7
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -
   * - MiniMaxAI/MiniMax-M3
     -
     - ✓
     - ✓
     -
     -
     -
     -
     -

.. note::

   - FP8 means ``OCP fp8_e4m3`` data type quantization.
   - INT includes INT8, INT4, UINT4 data type quantization.
   - MX includes OCP data type MXFP4, MXFP6E3M2, MXFP6E2M3.
   - AWQ supports INT4 and UINT4 weight-only quantization.
   - GPTQ only supports QuantScheme as 'PerGroup' and 'PerChannel'.
   - ``\*`` represents different model sizes, such as ``7b``.
   - meta-llama/Llama-3.2-\*B-Vision models only quantize language parts.
   - moonshotai/Kimi-K2.5-\*, moonshotai/Kimi-K2-Instruct-\*, moonshotai/Kimi-K2-Thinking-\*, and deepseek-ai/DeepSeek-V3.2-\* are supported via file-to-file quantization mode.

Preparation
-----------

For Llama2 models, download the HF Llama2 checkpoint. The Llama2 models checkpoint can be accessed by submitting a permission request to Meta. For additional details, see the Llama2 page on Huggingface. Upon obtaining permission, download the checkpoint to the `[llama checkpoint folder]`.

Quantization & Export Scripts & Import Scripts
----------------------------------------------

You can run the following Python scripts in the current path. Here we use Llama as an example.

.. note::

   - To avoid memory limitations, GPU users can add the `--multi_gpu` argument when running the model on multiple GPUs.
   - CPU users should add the `--device cpu` argument.

Multi-GPU Placement (``--multi_gpu``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--multi_gpu balanced`` when the default ``--multi_gpu`` placement overloads the last GPU and runs out of memory. It redistributes layers more evenly across GPUs so a single device is not saturated.

.. code-block:: bash

   python3 quantize_quark.py --model_dir [model checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme fp8 \
                             --multi_gpu balanced

Multi-GPU Loading of Very Large MoE Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For very large MoE models (e.g., GLM-5, Qwen3.5-MoE, Kimi-K2.5, DeepSeek-V3) placed across multiple GPUs, Quark automatically throttles the Hugging Face parallel safetensors loader to a single worker. This avoids contention on the HIP/CUDA caching allocator on GPU 0, which would otherwise surface as ``HSA_STATUS_ERROR_OUT_OF_RESOURCES`` (ROCm) or a hang during ``caching_allocator_warmup``.

The throttle engages only when the model is placed on multiple GPUs (``--multi_gpu`` or ``--multi_device``) **and** exceeds an internal size threshold (~30 000 quantized ``nn.Linear`` modules). Single-GPU runs and smaller models are unaffected. To override the worker count, set the ``QUARK_HF_LOADER_WORKERS`` environment variable:

.. code-block:: bash

   export QUARK_HF_LOADER_WORKERS=4   # any positive integer

On Linux, also ensure ``vm.max_map_count`` is at least ``1048576`` (``4194304`` recommended). Quark prints a warning when the value is too low. Raise it with:

.. code-block:: bash

   sudo sysctl -w vm.max_map_count=4194304

Recipe 1: Evaluation of Llama Float16 Model without Quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --skip_quantization

Recipe 2: FP8 (OCP fp8_e4m3) Quantization & Json_SafeTensors_Export with KV Cache
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme fp8 \
                             --kv_cache_dtype fp8 \
                             --num_calib_data 128 \
                             --model_export hf_format

Recipe 3: INT4 Weight-Only Quantization & Json_SafeTensors_Export with AWQ
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme int4_wo_128 \
                             --num_calib_data 128 \
                             --quant_algo awq \
                             --dataset pileval_for_awq_benchmark \
                             --seq_len 512 \
                             --model_export hf_format

Recipe 4: INT8 Static Quantization & Json_SafeTensors_Export (on CPU)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme int8 \
                             --num_calib_data 128 \
                             --device cpu \
                             --model_export hf_format

Recipe 5: UINT4 Weight-Only Quantization & GGUF_Export with AWQ
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme uint4_wo_32 \
                             --quant_algo awq \
                             --num_calib_data 128 \
                             --dataset pileval_for_awq_benchmark \
                             --model_export gguf

Recipe 6: OCP MX Quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Quark now supports the datatype OCP MXFP4, MXFP6E3M2, MXFP6E2M3. Take ``mxfp4`` scheme as an example to quantize the model to datatype OCP MX:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme mxfp4 \
                             --num_calib_data 32

Other available MX schemes include ``mxfp6_e3m2``, ``mxfp6_e2m3`` and ``mxfp4_fp8``.

Recipe 7: PTPC_FP8 (activation fp8_e4m3 dynamic per-token, weight fp8_e4m3 per-channel) Quantization & Json_SafeTensors_Export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme ptpc_fp8 \
                             --num_calib_data 128 \
                             --model_export hf_format

Recipe 8: BFP16 Quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Quark now supports the datatype BFP16 (Block Floating Point 16 bits). Use the following command to quantize the model to datatype BFP16:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme bfp16 \
                             --num_calib_data 16

Recipe 9: MX6 Quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~

Quark now supports the datatype MX6. Use the following command to quantize the model to datatype MX6:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --output_dir output_dir \
                             --quant_scheme mx6 \
                             --num_calib_data 16

Recipe 10: Import Quantized Model & Evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The quantized model can be imported and evaluated:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [llama checkpoint folder] \
                             --import_model_dir [path to quantized model] \
                             --model_reload

.. note::

   Exporting quantized BFP16 and MX6 models is not supported yet.

Recipe 11: File-to-File Quantization (No Full Model Loading)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--quant_flow`` selects which execution flow ``quantize_quark.py`` runs:

- ``standard`` (default): load the full model into memory, the flow used by Recipes 1-10 above.
- ``file2file``: quantize safetensors shards directly without loading the full model into memory; requires ``--model_export hf_format``. Described in this recipe.
- ``per_block``: load decoder blocks lazily between weight and activation calibration, keeping only ``--gpu_resident_blocks`` blocks GPU-resident at a time. Described in Recipe 12.

For ultra-large models (e.g., 600B+) that cause OOM when loaded into memory, Quark provides a file-to-file quantization workflow via the ``--quant_flow file2file`` mode.
It quantizes safetensors files **one-by-one** without loading the full model, so peak memory is proportional to a single file (~5-10 GB) rather than the entire model.

This mode supports **weight-only quantization** and **dynamic activation quantization + weight quantization**, exports **hf_format** only, and can also accept pre-quantized inputs (FP8, compressed-tensors) and re-quantize them to a different format. For example, the command below runs file-to-file quantization to MXFP4 and shows common layer exclusions:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [model checkpoint folder] \
                             --output_dir [output folder] \
                             --quant_scheme mxfp4 \
                             --exclude_layers "*self_attn*" "*mlp.gate" "*mlp.gate.linear" "*lm_head" \
                             --quant_flow file2file \
                             --skip_evaluation

.. note::

   ``--file2file_quantization`` still works but is deprecated; use ``--quant_flow file2file`` instead.

Recipe 12: Per-Block Quantization (Lazy Decoder-Block Loading)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Recipe 11 keeps peak memory low by never building the model, which is why it cannot run activation calibration.
``--quant_flow per_block`` covers the case Recipe 11 cannot: a model that is too large to hold on GPU, but whose
quantization scheme still needs **activation calibration**, and therefore real forward passes.

By default, the model is loaded on CPU. Weight and bias quantizers are calibrated one at a time on the accelerator given by
``--device``; their state is returned to CPU before a lazy loader is installed on the decoder blocks. During
activation calibration, each block's weights are pulled onto the GPU right before its forward and released
right after, so GPU memory holds one decoder block at a time instead of the whole stack. Offloaded
blocks with materialized weights are cached in CPU RAM; blocks whose weights are on meta are streamed from
the safetensors shards (which requires ``model.safetensors.index.json``). After calibration the model runs
post-calibration optimization, then the loader is finalized to CPU before the model continues through freeze
and export as usual.

Models prepared with experimental functional parameter quantization are not supported by this loader.
Use the standard flow or preprocess those parameters into quantized modules before using ``per_block``.

.. code-block:: bash

   python3 quantize_quark.py --model_dir [model checkpoint folder] \
                             --output_dir [output folder] \
                             --quant_scheme nvfp4 \
                             --num_calib_data 128 \
                             --exclude_layers "*lm_head" "*vision_tower*" "*multi_modal_projector*" "*block_sparse_moe.gate" \
                             --model_export hf_format \
                             --quant_flow per_block \
                             --skip_evaluation

``--gpu_resident_blocks N`` keeps the first ``N`` decoder blocks permanently on the GPU and lazy-loads the rest.
The default is ``0`` (every block lazy-loaded, lowest GPU memory). Raise it to trade GPU memory for fewer
weight transfers when you have headroom:

.. code-block:: bash

   python3 quantize_quark.py --model_dir [model checkpoint folder] \
                             --output_dir [output folder] \
                             --quant_scheme nvfp4 \
                             --num_calib_data 128 \
                             --model_export hf_format \
                             --quant_flow per_block \
                             --gpu_resident_blocks 2 \
                             --skip_evaluation

For multimodal models the lazy loader targets the language/text decoder stack, so vision encoder layers are
left alone.

For a model too large for a single GPU, add ``--multi_gpu`` or ``--multi_device`` to load it with HF/Accelerate
device dispatch. Blocks placed on a GPU stay there; CPU-offloaded blocks are moved to a GPU only while they run.

.. code-block:: bash

   python3 quantize_quark.py --model_dir MiniMaxAI/MiniMax-M3 \
                             --output_dir [output folder] \
                             --quant_scheme nvfp4 \
                             --num_calib_data 128 \
                             --exclude_layers "*lm_head" "*vision_tower*" "*multi_modal_projector*" "*patch_merge_mlp*" "*block_sparse_moe.gate" "*self_attn*" \
                             --no_trust_remote_code \
                             --model_export hf_format \
                             --quant_flow per_block \
                             --multi_device \
                             --batch_size 8 \
                             --skip_evaluation

``--batch_size`` is used as given and ``--gpu_resident_blocks`` does not apply. Each decoder block must fit on
one GPU or CPU, and quantized modules outside the decoder must not be offloaded; the command above excludes them.

.. note::

   By default, this flow has three requirements:

   - The scheme must have activation qparams to calibrate, in eager mode. Static activations qualify, and
     so do dynamic activations that carry a calibrated per-tensor scale -- ``nvfp4``, used in the commands
     above, is dynamic and works. What is rejected is a config with nothing to calibrate at all:
     weight-only, fully dynamic without a per-tensor scale (``mxfp4``), or ``fx_graph_mode``. Those run no
     calibration forward pass, so the lazy loader would never fire and the full model would be loaded into
     memory anyway; use Recipe 11 for them.
   - The model must come from ``from_pretrained()``, since the loader reads the checkpoint directory from
     ``model.config._name_or_path``.
   - An accelerator must be available. The model itself is always loaded on CPU, but blocks are streamed
     onto the device given by ``--device``, and ``--device cpu`` is rejected because CPU is the offload
     target. ``--device`` takes ``cuda`` or ``cpu``, so use ``CUDA_VISIBLE_DEVICES`` to choose which GPU
     the blocks run on; the library API takes any device, including ``cuda:1``.

Tutorial: Running a Model Not on the Supported List
---------------------------------------------------

For a new model that is not listed in Quark, you need to register a custom LLMTemplate in `quantize_quark.py`. The script automatically obtains the model type from `model.config.model_type` and checks if a corresponding template is available.

Follow these steps:

1. Check the model type.

   When you run the script with an unsupported model, you will see an error message like:

   .. code-block:: text

      [ERROR]: Model type 'internlm2' is not supported.

      Available templates: ['chatglm', 'cohere', 'dbrx', 'deepseek', ...]

      To add support for this model, uncomment and modify the 'Custom Model Templates'
      section at the top of this file to register a template for 'internlm2'.

   The model type is obtained from `model.config.model_type`. You need to create a template that matches this model type.

2. Register a custom LLM template in `quantize_quark.py`.

   Open `quantize_quark.py` and find the commented-out "Custom Model Templates" section at the top of the file. Uncomment and modify it to match your model's architecture.

   .. code-block:: python

      from quark.torch import LLMTemplate

      # --- Custom Model Templates ---
      # Define templates for model architectures not in the built-in list.
      # Model: internlm/internlm2-chat-7b
      internlm2_template = LLMTemplate(
          model_type="internlm2",            # Must match model.config.model_type
          kv_layers_name=["*wqkv"],          # KV projection layer patterns
          q_layer_name="*wqkv",              # Q projection layer pattern
          exclude_layers_name=["lm_head"],   # Layers to exclude from quantization
      )
      LLMTemplate.register_template(internlm2_template)
      print(f"[INFO]: Registered template '{internlm2_template.model_type}'")

   To determine the correct layer name patterns for your model, you can print the model structure:

   .. code-block:: python

      print(model)

   Or use ``model.named_modules()`` to list all layer names.

3. [Optional] Register a custom quantization scheme.

   If you need a quantization scheme that is not built-in, you can register it in the "Custom Quantization Schemes" section:

   .. code-block:: python

      from quark.torch.quantization.config.config import (
          Int8PerTensorSpec,
          QLayerConfig,
      )

      # --- Custom Quantization Schemes ---
      # INT8 weight-only quantization
      int8_wo_scheme = QLayerConfig(weight=Int8PerTensorSpec().to_quantization_spec())
      LLMTemplate.register_scheme("int8_wo", config=int8_wo_scheme)
      print(f"[INFO]: Registered quantization scheme 'int8_wo'")

   Then you can use ``--quant_scheme int8_wo`` when running the script.

4. [Optional] If using AWQ, GPTQ, SmoothQuant, or Rotation algorithms.

   For GPTQ:

   In the config json file, you should collate all linear layers in decoder layers and put them in the `inside_layer_modules` list and put the decoder layers name in the `model_decoder_layers` list.

   For AWQ:

   You could refer to the :doc:`AWQ documentation <../pytorch/awq_document>` for guidance on writing the configuration file.

   For SmoothQuant:

   You could refer to the :doc:`SmoothQuant documentation <../pytorch/smoothquant>` for guidance on writing the configuration file.

   After creating the config json file, pass it via command line argument:

   .. code-block:: bash

      python quantize_quark.py \
          --model_dir <model_path> \
          --quant_scheme int4_wo_128 \
          --quant_algo awq \
          --quant_algo_config_file awq ./awq_config.json

   You can specify multiple algorithm config files:

   .. code-block:: bash

      python quantize_quark.py \
          --model_dir <model_path> \
          --quant_scheme int4_wo_128 \
          --quant_algo awq,smoothquant \
          --quant_algo_config_file awq ./awq_config.json \
          --quant_algo_config_file smoothquant ./smoothquant_config.json

End to end tutorials
--------------------

In addition to the snippets above, you can refer to end-to-end tutorials:

.. toctree::
   :caption: More examples
   :maxdepth: 1

   FP4 Post Training Quantization (PTQ) for LLM models <../tutorials/torch/example_fp4>
   FP8 Post Training Quantization (PTQ) for LLM models <../tutorials/torch/example_fp8>

Tutorial: Generating AWQ Configuration Automatically (Experimental)
-------------------------------------------------------------------

We provide a script `awq_auto_config_helper.py` to simplify user operations by quickly identifying modules compatible with the "AWQ" and "SmoothQuant" algorithms within the model through `torch.compile`.

Installation
------------

This script requires PyTorch version 2.4 or higher.

Usage
-----

The `MODEL_DIR` variable should be set to the model name from Hugging Face, such as `facebook/opt-125m`, `Qwen/Qwen2-0.5B`, or `EleutherAI/gpt-j-6b`.

To run the script, use the following command:

.. code-block:: bash

   MODEL_DIR="your_model"
   python awq_auto_config_helper.py --model_dir "${MODEL_DIR}"


HF-dispatched per-block quantization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Models loaded with an HF/Accelerate ``device_map`` can use per-block quantization
while keeping resident decoder blocks on their mapped GPUs and loading CPU-offloaded
blocks on their execution GPU. Use ``ModelQuantizer(config, multi_device=True)``
with ``config.quant_flow = QuantFlow.per_block``. ``quantize_model`` prepares
the HF block state and preprocesses the model internally; no separate preparation
call is needed. Do not call ``preprocess_for_quantization`` before ``quantize_model``
on these models: it would replace offloaded MoE expert weights without CPU backing.
Calibration keeps each complete input batch; freeze and Safetensors
export retain the same placement. This path applies to device maps spanning multiple
devices or using Accelerate CPU offload; single-device models keep the existing
per-block flow.

Reserve memory for a complete offloaded block, quantizer state, workspace, input
batch and native model caches. Quantized modules outside the decoder blocks, such
as ``lm_head`` or vision modules, must stay resident on a device; exclude them or
keep them out of CPU offload. Decoder blocks split across devices and disk offload
are unsupported. This path supports eager calibration without advanced algorithms.
