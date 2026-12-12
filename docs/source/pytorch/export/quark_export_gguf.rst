.. Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.

.. _quark-torch-gguf-exporting:

GGUF Exporting
==============

Quantized models can be exported to the GGUF format of `llama.cpp <https://github.com/ggml-org/llama.cpp>`_ with
``export_gguf``. Two weight-only quantization paths are supported:

* The legacy path: asymmetric int4 per_group quantization with ``group_size=32`` (written as ``Q4_1``). The models supported
  include Llama2-7b, Llama2-13b, Llama2-70b, and Llama3-8b.
* The block-format path: the ``gguf_*`` data types below. Quark encodes each weight into the llama.cpp block layout, which is
  byte-identical to what ``llama-quantize`` writes for the same weight and the same importance matrix.

GGUF block formats
------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 15 15 35

   * - Data type
     - GGML type
     - Bits per weight
     - Block size
     - Importance matrix
   * - ``gguf_q4_0``, ``gguf_q4_1``
     - ``Q4_0``, ``Q4_1``
     - 4.5, 5.0
     - 32
     - optional
   * - ``gguf_q5_0``, ``gguf_q5_1``
     - ``Q5_0``, ``Q5_1``
     - 5.5, 6.0
     - 32
     - optional
   * - ``gguf_q8_0``
     - ``Q8_0``
     - 8.5
     - 32
     - ignored
   * - ``gguf_iq4_nl``
     - ``IQ4_NL``
     - 4.5
     - 32
     - optional
   * - ``gguf_q4_k``, ``gguf_q5_k``, ``gguf_q6_k``
     - ``Q4_K``, ``Q5_K``, ``Q6_K``
     - 4.5, 5.5, 6.5625
     - 256
     - optional
   * - ``gguf_iq4_xs``
     - ``IQ4_XS``
     - 4.25
     - 256
     - optional
   * - ``gguf_q2_0``
     - ``Q2_0``
     - 2.25
     - 64
     - ignored
   * - ``gguf_q2_0_imatrix``
     - ``Q2_0``
     - 2.25
     - 64
     - optional
   * - ``gguf_iq2_s``
     - ``IQ2_S``
     - 2.5625
     - 256
     - optional, strongly recommended
   * - ``gguf_iq2_xxs``, ``gguf_iq2_xs``
     - ``IQ2_XXS``, ``IQ2_XS``
     - 2.0625, 2.3125
     - 256
     - required

The ``in_features`` of every quantized layer must be a multiple of the block size of its format, otherwise
``quantize_model`` raises an error that names the layer. Exclude the layer, or give it a format with a smaller block size.
Like ``llama-quantize``, Quark refuses to quantize with ``gguf_iq2_xxs`` or ``gguf_iq2_xs`` without an importance matrix.
``llama-quantize`` also refuses ``IQ2_S`` without one, because the result is poor.

``gguf_q2_0_imatrix`` is not supported with GPTQ.

Example of GGUF quantization with one format
--------------------------------------------

Every quantized linear layer gets the same format. The template excludes ``lm_head``, which stays in floating point.

.. code:: python

   from quark.torch import LLMTemplate, ModelQuantizer, export_gguf

   template = LLMTemplate.get("llama")
   quant_config = template.get_config(scheme="gguf_q4_k")
   quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration_dataloader)

   export_gguf(quantized_model, output_dir="/path/to/output", model_type="llama", tokenizer_path="/path/to/model")

After running the code above successfully, there will be a ``.gguf`` file under the output directory, ``llama.gguf`` for example.
An embedding is only quantized when it is configured explicitly, for example with ``layer_type_quant_config={nn.Embedding: ...}``.
It takes any format that needs no importance matrix and is encoded without one, like the ``token_embd`` tensor of llama.cpp.
A GGUF-quantized model cannot be exported with ``export_safetensors``: use ``export_gguf``.

Using an importance matrix
--------------------------

The importance matrix (imatrix) of llama.cpp is the mean squared activation of each input channel. The block encoders use it
to choose the scales and codes that are the most accurate where the activations are large. The ``imatrix`` algorithm collects
it on the calibration data, and ``imatrix_apply`` attaches it to the weights before they are quantized:

.. code:: python

   from quark.torch.algorithm.imatrix import ImatrixApplyConfig, ImatrixConfig

   quant_config = template.get_config(scheme="gguf_q4_k")
   quant_config.algo_config = [
       ImatrixConfig(model_decoder_layers="model.layers", output_path="/path/to/imatrix.safetensors"),
       ImatrixApplyConfig(imatrix_path="/path/to/imatrix.safetensors", model_decoder_layers="model.layers", require_all=True),
   ]
   quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration_dataloader)

``ImatrixApplyConfig`` also reads an imatrix written by llama.cpp (the GGUF format of ``llama-imatrix``, or the legacy ``.dat``
format). In the other direction, ``quark.torch.algorithm.imatrix.io.export_llamacpp_imatrix`` writes a Quark imatrix in the
llama.cpp format, so that ``llama-quantize --imatrix`` and Quark use the same matrix. With ``require_all=True``, a layer that the
imatrix does not cover raises an error instead of being quantized without one.

Using GPTQ
----------

GPTQ encodes one block of input channels at a time and propagates the error of each block to the later input channels. It
weights the block encoder by the diagonal of its Hessian, which is the importance matrix of the same calibration inputs, so it
needs no ``imatrix`` algorithm, also for ``gguf_iq2_xxs`` and ``gguf_iq2_xs``:

.. code:: python

   quant_config = template.get_config(scheme="gguf_iq2_xxs", algorithm="gptq")
   quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration_dataloader)

* The layers that GPTQ does not quantize, outside ``model_decoder_layers`` or not selected by ``inside_layer_modules``, are
  encoded without an importance matrix. If one of them has a format that needs one, GPTQ raises an error before any layer is
  quantized.
* ``gguf_q4_0``, ``gguf_q4_1``, ``gguf_q5_0`` and ``gguf_q5_1`` are encoded without the weighting: their weighted path weights
  each value with statistics of its whole row, which an encoding block by block cannot reproduce.
* ``GPTQConfig(importance_weighting=False)`` turns the weighting off for all formats. ``desc_act`` is ignored: the blocks are
  processed in channel order.
* Mixture-of-Experts weights fused into one module (the GPTQ family with packed experts) cannot use the GGUF formats:
  ``quantize_model`` raises an error. Set ``QUARK_UNFUSED_MOE_ALGO=1`` to split the experts per expert.

GSM8K accuracy of Qwen3-8B (bf16: 88.3), 5-shot, strict match over the 1,319 questions, and in parentheses the KL divergence
to bf16 on the wikitext-2 test set, in windows of 2,048 tokens. GPTQ is weighted by default for the GGUF formats, and with
``importance_weighting=True`` for ``uint4_wo_128``; unweighted is ``importance_weighting=False``:

.. list-table::
   :header-rows: 1

   * - Data type
     - GPTQ, unweighted
     - ``imatrix_apply``
     - GPTQ, weighted
   * - ``gguf_iq2_xxs``
     - needs an importance matrix
     - 22.1 (1.022)
     - 38.6 (0.631)
   * - ``gguf_iq2_xs``
     - needs an importance matrix
     - 52.5 (0.616)
     - 58.8 (0.430)
   * - ``gguf_iq2_s``
     - 46.2 (0.534)
     - 65.9 (0.441)
     - 70.1 (0.322)
   * - ``uint4_wo_128``
     - 87.0 (0.0539)
     - 86.1 (0.0818)
     - 87.3 (0.0505)

On five models (Llama-3.2-1B, Qwen3-4B, Qwen3-8B, Mistral-7B and Qwen2.5-7B), weighted GPTQ scores 3.9 to 33.8 GSM8K points
above unweighted GPTQ at ``gguf_iq2_s``, and -1.7 to +4.9 points at 4 bits (``gguf_iq4_xs``, ``uint4_wo_128``). In 39 of the
45 cases (five models, these three data types, and wikitext-2, code and pile text), its KL divergence is lower with each of
three calibration sets, and in none is it higher with all three.

Not every model gains. On Qwen3.8-27B with ``gguf_iq2_s``, weighted GPTQ scores 86.7 and ``imatrix_apply`` 88.9. This model
mixes linear-attention (Gated DeltaNet) layers with full attention, and the loss comes from the linear-attention
projections that GPTQ quantizes: the ``imatrix_apply`` model with only those projections taken from the GPTQ model scores
86.5. Check the accuracy on your model before choosing.

To reproduce a cell, quantize with the calibration data of the table and save the decoded weights as a bf16 checkpoint. For the
``imatrix_apply`` column, use ``algorithm=["imatrix", "imatrix_apply"]`` instead (see :doc:`../imatrix`):

.. code:: python

   import torch
   from datasets import load_dataset
   from transformers import AutoModelForCausalLM, AutoTokenizer

   from quark.torch import LLMTemplate, ModelQuantizer
   from quark.torch.quantization.config.config import GPTQConfig

   model_id = "Qwen/Qwen3-8B"
   tokenizer = AutoTokenizer.from_pretrained(model_id)
   model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()

   # The first 128 pile-val documents of at least 512 tokens, cut to 512 tokens, in batches of 8.
   rows = []
   for row in load_dataset("mit-han-lab/pile-val-backup", split="validation"):
       ids = tokenizer(row["text"].strip(), return_tensors="pt").input_ids
       if ids.shape[1] >= 512:
           rows.append(ids[:, :512])
       if len(rows) == 128:
           break
   calibration = [batch.to("cuda") for batch in torch.cat(rows).split(8)]

   gptq_config = GPTQConfig(
       model_decoder_layers="model.layers",
       inside_layer_modules=["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj", "self_attn.o_proj",
                             "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"],
   )
   quant_config = LLMTemplate.get("qwen3").get_config(
       scheme="gguf_iq2_s", algorithm="gptq", algo_configs={"gptq": gptq_config}
   )
   quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration)

   # A GGUF weight is encoded at each use: save the decoded weights once.
   decoded = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
   with torch.no_grad():
       for name, module in quantized_model.named_modules():
           if getattr(module, "weight_quantizer", None) is not None:
               decoded.get_submodule(name).weight.copy_(module.weight_quantizer(module.weight))
   decoded.save_pretrained("qwen3-8b-gguf_iq2_s-gptq")
   tokenizer.save_pretrained("qwen3-8b-gguf_iq2_s-gptq")

Then evaluate the checkpoint with lm-evaluation-harness (0.4.13 on vLLM 0.22 for the table):

.. code:: bash

   lm_eval --model vllm \
       --model_args pretrained=qwen3-8b-gguf_iq2_s-gptq,dtype=auto,max_model_len=4096,enforce_eager=True,seed=0 \
       --tasks gsm8k --num_fewshot 5 --batch_size auto --seed 0

Mixed-precision recipes of llama.cpp
------------------------------------

A ``llama-quantize`` file type such as ``Q4_K_M`` does not use one format: llama.cpp assigns a format to each tensor from its
role, its layer index and the shape of the model. ``LLMTemplate.get_gguf_recipe_config``
returns the equivalent Quark configuration, so that the exported file has the same type for every tensor as the llama.cpp file:

.. code:: python

   quant_config = template.get_gguf_recipe_config("q4_k_m", model.config, has_imatrix=True, model=model)
   quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration_dataloader)

The supported recipes are ``q4_k_m``, ``q4_k_s``, ``q4_0``, ``q4_1``, ``iq4_nl``, ``iq4_xs``, ``q5_k_m``, ``q5_k_s``, ``q5_0``,
``q5_1``, ``q6_k`` and ``q8_0``, listed by ``LLMTemplate.get_supported_gguf_recipes``.

* ``has_imatrix`` has to say whether the configuration also uses an importance matrix: llama.cpp picks a different type for some
  ``ffn_down`` tensors of the ``q4_0``, ``q5_0``, ``iq4_nl`` and ``iq4_xs`` recipes in that case.
* With ``model=``, every pattern of the recipe is checked against the model, so that a naming mismatch fails instead of
  silently giving a tensor the wrong format.
* The embedding and the output projection get the types that llama.cpp gives them (``Q6_K``, or ``Q8_0`` for ``q8_0``). With
  tied embeddings, the file holds only ``token_embd.weight``, which llama.cpp uses as the output, and the output projection is
  quantized to the same format as the embedding.
* Architectures that llama.cpp gives extra rules (mixture of experts, Falcon, and some 70B models) are rejected rather than
  approximated. Their formats can still be assigned with ``layer_config``.
* ``kv_cache_scheme`` and ``attention_scheme`` are rejected: they would replace the GGUF types of the attention weights, and a
  GGUF file cannot store a quantized KV cache.

Using an architecture configuration
-----------------------------------

Choose a JSON configuration that matches the checkpoint architecture. From
``examples/torch/language_modeling/llm_ptq``, run:

.. code:: bash

   python quantize_quark.py --model_dir /path/to/checkpoint \
       --quant_scheme gguf_q4_k --model_export gguf --output_dir ./output_dir \
       --gguf_architecture_config /path/to/architecture.json

The Python API accepts the same configuration through the ``architecture_config``
argument to ``quark.torch.export_gguf``.

The installed ``gguf`` package and inference runtime must support the exported
architecture and tensor formats.

See :doc:`gguf_llamacpp` for running the exported file.

Example of GGUF Exporting (for already quantized model)
-------------------------------------------------------

.. code:: python

   from quark.torch import export_gguf

   model_dir = "meta-llama/Llama-2-7b-chat-hf"
   export_gguf(quantized_model, output_dir="./output_dir", model_type="llama", tokenizer_path=model_dir)

After running the code above successfully, there will be a ``.gguf``
file under output_dir, ``./output_dir/llama.gguf`` for example.

.. toctree::
   :hidden:
   :caption: GGUF Exporting
   :maxdepth: 1

   gguf_llamacpp
