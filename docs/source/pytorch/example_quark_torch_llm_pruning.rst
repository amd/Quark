.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

Pruning
=======

.. note::

   For information on accessing Quark PyTorch examples, refer to :doc:`Accessing PyTorch Examples <pytorch_examples>`.
   This example and the relevant files are available at ``/torch/language_modeling/llm_pruning``.

This topic contains examples of pruning language models (such as Qwen, Phi, Yi, and Llama) using Quark.

Supported Models
----------------

All results use an ``mlp_pruning_ratio`` of 0.25, set in ``models/<model_type>/osscar_config.json``. The Before Pruning column comes from Recipe 1 and the After Pruning column from Recipe 2. The pruning rate is the fraction of parameters removed.

The results were measured on AMD Instinct MI250 using four GPU devices (ROCm shows each MI250 as two devices), with Python 3.13, PyTorch 2.15.0, ROCm 7.14, and Transformers 5.22.2. With PyTorch 2.11.0 and ROCm 7.2, the After Pruning perplexity differed from this table by up to 1.2.

+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| Model Name                            | Model Size | Pruning Rate | Pruned Model Size | Before Pruning PPL On Wiki2 | After Pruning PPL On Wiki2 |
+=======================================+============+==============+===================+=============================+============================+
| Qwen/Qwen3-14B                        | 14.8B      | 18.1055%     | 12.1B             | 8.6447                      | 11.7547                    |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| microsoft/phi-4                       | 14.7B      | 18.7763%     | 11.9B             | 6.4643                      | 8.4916                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| 01-ai/Yi-1.5-9B                       | 8.8B       | 18.8115%     | 7.2B              | 5.4832                      | 7.7331                     |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+
| meta-llama/Meta-Llama-3.1-8B          | 8.0B       | 17.5497%     | 6.6B              | 6.2443                      | 14.5177                    |
+---------------------------------------+------------+--------------+-------------------+-----------------------------+----------------------------+

Preparation
-----------

Download the Hugging Face checkpoint of the model and pass its local directory as ``--model_dir``. The Model Name column lists Hugging Face model IDs.

Pruning Scripts
---------------

Run the following commands from ``examples/torch/language_modeling/llm_pruning``. The examples use ``meta-llama/Meta-Llama-3.1-8B``.

.. note::

    - ``--multi_gpu`` spreads the model across all visible GPUs. The table was measured this way.
    - To run on CPU, replace ``--multi_gpu`` with ``--device cpu``.

Recipe 1: Evaluation without Pruning
------------------------------------

Evaluates the unpruned model and reports its WikiText-2 perplexity.

.. code-block:: bash

    python3 main.py --model_dir [meta-llama/Meta-Llama-3.1-8B checkpoint folder] \
                             --multi_gpu \
                             --skip_pruning

Recipe 2: Pruning and Saving to Safetensors
-------------------------------------------

Prunes the MLP intermediate size with OSSCAR, runs blockwise tuning to recover accuracy, saves the pruned model as safetensors, and reports its WikiText-2 perplexity.

.. code-block:: bash

    python3 main.py --model_dir [meta-llama/Meta-Llama-3.1-8B checkpoint folder] \
                             --multi_gpu \
                             --pruning_algo "osscar" \
                             --batch_size 4 \
                             --num_calib_data 1024 \
                             --blockwise_tuning \
                             --save_pruned_model \
                             --save_dir save_dir
