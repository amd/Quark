.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _eagle4-quick-start:

EAGLE-4 Quick Start for Qwen3.5-4B
==================================

.. warning::

   Speculative decoding is an **experimental** feature. The scripts, flags and settings described here may
   change in a future release.

This is the small entry point to the EAGLE-4 pipeline: the ``qwen3_5_4b_quick_start`` runner profile trains the
dense, single-layer EAGLE-4 draft for ``Qwen/Qwen3.5-4B``. It is the same pipeline, the same TorchSpec revision
and the same draft structure as the :doc:`Qwen3.8-27B best recipe <eagle4_best_recipe>`, on a target about a
seventh the size, so a run needs less disk and less time. Read the best recipe for the parts that do not depend on
the target: resuming an interrupted run, the optional second stage (the low-rank candidate head).

What the profile sets
---------------------

.. list-table::
   :header-rows: 1

   * - Setting
     - Qwen3.5-4B quick start
     - Qwen3.8-27B best recipe
   * - Draft hidden size, heads, intermediate size
     - 2560, 20 x 128, 8192
     - 5120, 40 x 128, 16384
   * - Auxiliary target layers
     - ``[3, 15, 27]`` (of 32)
     - ``[3, 31, 59]`` (of 64)
   * - Output head
     - tied to the embedding
     - separate ``lm_head``
   * - Chat template
     - ``qwen3.5-thinking``
     - ``qwen3.8-thinking``
   * - Default prompts
     - 20,000
     - 150,000
   * - Free disk checked at start
     - 150 GB
     - 300 GB

Both targets are hybrid models (three linear-attention layers to one full-attention layer) with a vision tower the
run does not load. The draft structure is the 27B one: one sliding-window attention layer (window 4096), the three
tapped hidden states fused through ``fc`` with a per-state ``fc_norm``, and the full 248,320-token vocabulary.

Two choices are specific to this profile and are not taken from a published checkpoint, because none exists for this
target:

* **Draft dimensions.** The 27B draft uses 128-dimension heads, as many heads as ``hidden_size / 128`` and an
  intermediate size a little below the target's. The 4B draft keeps the 128-dimension heads and uses 20 heads with
  an intermediate size of 8192 (the target's is 9216).
* **Tapped layers.** The 27B draft taps layers 3, 31 and 59, which are full-attention layers near the start, the
  middle and the end of the target. The 4B draft taps layers 3, 15 and 27, the full-attention layers at the same
  relative depths of a 32-layer target.

Treat both as a starting point. The quick start checks that the pipeline runs and the draft trains; it does not claim
the best draft for this target.

Prepare and run
---------------

A working `Docker environment <https://docs.docker.com/engine/install/>`_ is required; verify that ``docker info``
succeeds. The profile pins the TorchSpec revision that builds the EAGLE-4 draft, so it needs its own cache directory.

.. code-block:: bash

   python3 -m quark.experimental.speculative_decoding.setup \
       --base_model Qwen/Qwen3.5-4B \
       --runner-profile qwen3_5_4b_quick_start

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/eagle4_qwen3_5_4b.yaml

For a plumbing check on a few thousand prompts, add ``execution.profile=quick``. To use fewer GPUs, set
``execution.world_size``, ``execution.inference_num_gpus`` and ``execution.training_num_gpus`` (for four GPUs: 4, 2
and 2). The profile can also be run from the source tree with ``bash eagle4/qwen3_5_4b_quick_start/run.sh``.

The run writes the dense draft to ``release/draft_hf`` under the output directory, in the native EAGLE-4 layout. The
benchmark phase is skipped: vLLM's ``eagle3`` method cannot load an EAGLE-4 draft. To add the low-rank candidate head,
set ``candidate_head.enabled: true`` in the recipe; the phase and its tools are described in the best recipe, and have
been exercised on the 27B profile only.
