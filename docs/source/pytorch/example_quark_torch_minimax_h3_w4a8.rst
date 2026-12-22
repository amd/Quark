.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

MiniMax-H3 W4A8 SVDQuant for vLLM-Omni
======================================

.. note::

    In this documentation, **AMD Quark** is sometimes referred to simply as
    **"Quark"** for ease of reference. For information on accessing Quark PyTorch
    examples, refer to :doc:`Accessing PyTorch Examples <pytorch_examples>`.

.. warning::

    **Experimental -- external dependency not yet merged.**
    The serving step (step 3) requires ``quark_w4a8`` / ``quark_svdquant`` quantization
    methods in vLLM-Omni, which are proposed in
    `vllm-project/vllm-omni#6527 <https://github.com/vllm-project/vllm-omni/pull/6527>`__.
    The calibration and export steps work today; serving will work once that PR lands.

This example serves `MiniMax-H3 <https://huggingface.co/MiniMaxAI/MiniMax-H3>`__ audio-video
generation through `vLLM-Omni <https://github.com/vllm-project/vllm-omni>`__ in **W4A8** ---
MXFP4 weights and MXFP8 activations on AMD Instinct MI350-series GPUs (``gfx950``) --- using
:doc:`SVDQuant <svdquant>` low-rank error correction to recover the quality that plain
round-to-nearest W4A8 loses.

The complete recipe, including the measured benchmark, lives in
``examples/torch/experimental/minimax_h3/README.md``.

Why MiniMax-H3 needs a dedicated export path
--------------------------------------------

The usual SVDQuant flow --- ``SVDQuantProcessor.apply()`` on a diffusers pipeline followed by
``ModelQuantizer.quantize_model()`` --- does not apply to this model:

* MiniMax-H3 has no diffusers implementation. The Hugging Face repository ships no modeling
  code, so there is no ``pipe.transformer`` to hand to the processor.
* vLLM-Omni builds the DiT out of vLLM ``LinearBase`` subclasses, whereas
  ``SVDQuantProcessor`` rewrites ``nn.Linear`` modules in place.
* The checkpoint stores pre-fused projections: ``attn.qkv_proj`` is one grouped-QKV tensor
  and ``mlp.fc1`` is a merged gate/up tensor. Each logical projection needs its own
  factorization, assembled so that vLLM-Omni's fused-linear loader can narrow it back along
  the output axis.

The example therefore keeps Quark's algorithm and replaces only its plumbing: it applies the
same smoothing and ``_svd_decompose`` to the transformer's safetensors, layer by layer, and
writes a checkpoint that vLLM-Omni's ``quark_svdquant`` loader reads directly.
``verify_export_math.py`` asserts that the two agree, checking the smoothing factors, the
capture hook, the single-partition decomposition, and that a fused ``proj_up`` comes out
block diagonal, all against Quark's own implementation.

Recipe
------

Check the export math first; this needs no model and takes a few seconds:

.. code-block:: bash

    cd examples/torch/experimental/minimax_h3
    python verify_export_math.py

**1. Collect activation statistics.** Run the BF16 pipeline over a held-out prompt pool with
the capture hook installed. vLLM-Omni runs the transformer in a ``multiproc_executor`` worker
process, so the hook is delivered as a ``sitecustomize`` module --- the one injection point
that works regardless of process topology. It is inert unless ``H3_CALIB_OUT`` is set.

.. code-block:: bash

    PYTHONPATH=calib_hook H3_CALIB_OUT=calib/absmax \
        python calibrate.py --model /models/MiniMax-H3/FL2VA \
            --prompt-file calib_prompts.txt --steps 8 --trust_remote_code

With ``use_gptq=False`` and ``search_alpha=False``, ``SVDQuantProcessor`` consumes exactly one
statistic: ``ActivationSmoother.activation_max``, the per-input-channel absmax of each
linear's input. So that is all the hook records --- one K-vector per layer, a few MB in total.
Calibrate in BF16, at the serving resolution, step count and task: statistics collected from
an already-quantized model would fold quantization error into the smoothing factors, and an
activation channel's absmax depends on sequence length and on the timestep schedule.

**2. Export the calibrated checkpoint.** Exact SVD is roughly 100x faster on the GPU, and
some PyTorch builds ship without CPU LAPACK entirely.

.. code-block:: bash

    python export_minimax_h3_svdquant.py \
        --model /models/MiniMax-H3/FL2VA \
        --calib 'calib/absmax.rank*.pt' \
        --out /models/MiniMax-H3-svdquant \
        --rank 32 --alpha 0.5

Fused layers receive one *shared* smoothing vector, because every output partition sees the
same input, but an *independent* rank-32 factorization per partition, assembled
block-diagonally. Layer selection mirrors vLLM-Omni's ``get_quant_method``: layers built
without a quantization config pass through untouched, shape-rejected layers keep their stock
BF16 weight, and the exporter exits non-zero if any eligible layer had no calibration
statistics, so a partial capture cannot silently produce an incomplete checkpoint.

**3. Serve.**

.. code-block:: bash

    vllm serve /models/MiniMax-H3-svdquant/FL2VA \
        --omni --trust-remote-code --quantization quark_svdquant

Plain W4A8 without calibration is ``--quantization quark_w4a8`` and needs no export step.

Layer coverage
--------------

``adaln_proj`` has ``K = 2688`` and ``2688 % 256 = 128``, so it fails the kernel's tiling gate
and stays BF16. That is 39 % of the transformer's parameters, which caps the memory saving at
roughly 45 % rather than 75 %. It costs almost no speed, because adaLN is evaluated once per
timestep on a single token rather than per video token, while every token-wise GEMM
(``qkv_proj``, ``out_proj``, ``fc1``, ``fc2``) passes both the plain and the SVD shape gates.

Measured results
----------------

One MI355X (``gfx950``), FL2VA partition, ``t2va`` at 1344x768, 209 frames, 8 denoise steps,
no CPU offload, regional ``torch.compile`` active. Rank 32, ``alpha`` 0.5.

.. list-table:: Speed and memory, 100 videos per scheme
   :header-rows: 1
   :widths: 34 22 22 22

   * - Quantization
     - Mean per video
     - Peak VRAM
     - vs BF16
   * - BF16
     - 84.17 s
     - 135.4 GB
     - ---
   * - W4A8 round-to-nearest
     - 80.25 s
     - 107.1 GB
     - 1.049x, -28.3 GB
   * - W4A8 SVDQuant
     - 81.73 s
     - 110.9 GB
     - 1.030x, -24.5 GB

Within-scheme spread is under 1 s, so both speedups are real. The low-rank branch costs
1.48 s per video (1.8 %) and 3.8 GB over round-to-nearest, of which 0.59 GiB is the 209
rank-32 factor pairs at load time.

.. list-table:: VBench, 180 scored videos per scheme, all 16 dimensions
   :header-rows: 1
   :widths: 30 20 18 16 16

   * - Dimensions
     - Quantization
     - Score
     - Spread
     - Relative to BF16
   * - All 16
     - BF16
     - 0.6538
     - 0.0105
     - 1.000
   * - All 16
     - W4A8 round-to-nearest
     - 0.6072
     - 0.0206
     - 0.878
   * - All 16
     - W4A8 SVDQuant
     - 0.6665
     - 0.0268
     - 1.003
   * - Imaging quality only
     - BF16
     - 0.6756
     - 0.0190
     - 1.000
   * - Imaging quality only
     - W4A8 round-to-nearest
     - 0.5082
     - 0.0733
     - 0.752
   * - Imaging quality only
     - W4A8 SVDQuant
     - 0.7052
     - 0.0033
     - 1.044

``spread`` is each scheme's own seed-to-seed gap, the floor below which a difference is not
distinguishable from a change of seed. ``imaging_quality`` is the best-conditioned dimension here:
round-to-nearest drops 0.167 below BF16, a 25 % relative loss and more than twice the noise
floor, while calibrated SVDQuant recovers it and lands slightly above BF16 on both seed groups
independently.

Round-to-nearest scores *higher* than both other schemes on ``subject_consistency``,
``motion_smoothness``, ``temporal_flickering`` and ``background_consistency``, and also has
the lowest ``dynamic_degree`` by a wide margin, 0.467 against 0.667 for BF16. Those four metrics
reward frames that resemble each other, so a model that moves less scores higher on all of
them for free; the consistency metrics are measuring stillness and ``imaging_quality`` is
measuring blur.

.. note::

    Turn CPU offload off and leave ``enforce_eager`` off. With offload enabled, staging the
    video VAE back onto the GPU for decode overruns vLLM-Omni's 30 s asynchronous-output timeout;
    regional ``torch.compile`` covers the H3 DiT blocks and is part of every number above.

Related topics
--------------

* :doc:`SVD-Based Error Correction (SVDQuant) <svdquant>` --- the algorithm, its
  configuration, and the diffusers-based flow.
* :doc:`Quantizing Diffusion Models with Quark <example_quark_torch_diffusers>` --- SDXL,
  SD3 and Flux examples that do use a diffusers pipeline.
* :doc:`Activation/Weight Smoothing (SmoothQuant) <smoothquant>` --- the smoothing step
  SVDQuant builds on.
