.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

.. _eagle4-best-recipe:

EAGLE-4 Best Recipe for Qwen3.8-27B
===================================

This page describes the ``qwen3_8_27b_best_recipe`` runner profile, in ``eagle4/qwen3_8_27b_best_recipe``. It trains
the two stages of an EAGLE-4 draft for ``Qwen/Qwen3.8-27B`` through the same TorchSpec pipeline as the EAGLE-3 profiles
and exports them in the native EAGLE-4 layout:

* **Stage 1** trains the dense, single-layer draft.
* **Stage 2** (optional) trains a low-rank candidate head on top of the stage-1 draft.

Prepare and run
---------------

The profile pins a TorchSpec revision that has EAGLE-4 support, which differs from the revision the
EAGLE-3 profiles use. It therefore needs its own cache directory; the setup script moves an existing
checkout to the revision it is given.

.. code-block:: bash

   python3 -m quark.experimental.speculative_decoding.setup \
       --base_model Qwen/Qwen3.8-27B \
       --runner-profile qwen3_8_27b_best_recipe

   python3 -m quark.experimental.speculative_decoding.run \
       --config recipes/eagle4_qwen3_8_27b.yaml

A run against a TorchSpec checkout at any other revision stops before launching anything and prints the
setup command to use.

Resuming an interrupted run
---------------------------

An interrupted run resumes from its newest checkpoint: the runner restarts the training container (up to three
attempts) and points it at the checkpoints already written, and ``AUTO_RESUME=0`` retrains from scratch. The
resume restores the weights, the fp32 master weights, the AdamW moments and step counter, the learning-rate
schedule and the data position, so the run continues where the checkpoint left off.

The pinned TorchSpec revision does not restore the AdamW moments on its own: the checkpoint contains them, but
the loader finds no state to fill in on a fresh optimizer and drops them, and the log still reports the
optimizer as loaded. The profile therefore sets ``QSD_SITECUSTOMIZE=1``, which arms the Quark runtime patch
shared with the DFlash2 profile (``dflash_family/common/python/sitecustomize.py``). It restores the moments
before the checkpoint load, logs ``[qsd] adamw-restore ok``, and fails hard if the state comes back empty or
partial. It checks every TorchSpec function it patches against the pinned sources and refuses to run on a
revision it has not been validated on. ``train.sh`` mounts it first on ``PYTHONPATH``, and it chains to the
chat-template ``sitecustomize`` of this profile, so both stay active.

On a 16-step test (2 training and 2 inference GPUs, the container killed mid-epoch after a checkpoint), the
resumed run's loss stayed within 0.1 percent of an uninterrupted run on average, and the Adam step counter read
8 at step 8 as in the uninterrupted run. Without the patch the same test deviated by 2.5 percent on average
and the counter read 3.

The second stage
----------------

EAGLE-4 scores the whole vocabulary with a rank-``r`` head ``A (B h)``, keeps the best ``K`` tokens and rescores only
those with the unchanged dense ``lm_head``, so the low-rank head only has to put the right tokens on the shortlist.
TorchSpec cannot train it, so Quark does: it caches the target's hidden states for stage-1 training rows, trains only
the two factors from a truncated SVD of the dense head (forward KL from the dense head's softmax, drafter frozen),
evaluates on a held-out cache and exports the stage-1 tensors plus the factors, checked against the EAGLE-4 harness's
export contract. It runs on at most four GPUs.

Enable it with ``candidate_head.enabled: true`` in the recipe (or ``STAGE2=1`` with ``bash run.sh``). The run then adds
a caching step, the training, the export to ``release/draft_hf_stage2`` and a held-out evaluation after the stage-1
export; ``release/draft_hf`` is not modified. The recipe's ``candidate_head`` section sets the rank, the number of
candidates, the number of cached rows, the epochs and the learning rate. The phase is reused for the same stage-1 draft
and settings, resumes after an interruption, and adds its held-out numbers to ``report.json``. It needs the native
export (``EXPORT_VLLM=0``, which this profile sets) and about 250 GB for the default 4,096 cached rows. The profile
README describes running the tools one by one.

On this profile's held-out cache the evaluator reproduces the published numbers: an SVD head at rank 128 reaches 91.0
percent top-1 recall in 128 candidates (the paper: 91.5) and the published trained head 99.2 percent. On the draft this
profile trained, one run (rank 128, 128 candidates, 4,096 cached rows, 384 steps, learning rate 3e-4) gave:

.. list-table::
   :header-rows: 1

   * - Head
     - Top-1 recall in 128
     - Acceptance length from the shortlist
   * - Dense head (no shortlist)
     - 100 percent
     - 2.424
   * - Truncated SVD
     - 98.0 percent
     - 2.360
   * - Trained
     - 99.9 percent
     - 2.422

The export has the same 19 tensor names, shapes and dtypes and the same configuration as the published
``Qwen3.8-27B-EAGLE4``. The SVD head is much closer to the dense head on this draft than on the published one, so how
much training gains is specific to the draft. The acceptance length is TorchSpec's teacher-forced simulation on the
held-out cache, not a served speedup.

Comparison with the published draft
-----------------------------------

The table compares the draft this profile trained with ``EAGLE-Corp/Qwen3.8-27B-EAGLE4`` on Spec-Bench (480 questions,
560 generations including the second MT-Bench turns). Both drafts are served on one MI350X with SGLang through the
EAGLE-4 harness (``eagle-4-sglang-rocm`` image). Decoding is greedy, at most 1,024 new tokens, batch size 1, thinking
off. Ours is the stage-1 draft after three epochs on the full Tulu3 mixture with responses regenerated by the 27B, plus
the stage-2 head. *AL* is the accepted length (completion tokens per verify round), and *speedup* is the throughput
relative to the same server without speculation (77.4 tokens/s).

.. list-table::
   :header-rows: 1

   * - Draft
     - AL
     - Speedup
   * - Published
     - 5.11
     - 3.42x
   * - Ours
     - 5.51
     - 3.71x

These are single runs on a shared node, so the throughput has some noise, and the greedy output of each draft matches
the output without speculation on only about half of the generations, which looks like bf16 near-tie behaviour rather
than a speculation bug.

Running Spec-Bench
^^^^^^^^^^^^^^^^^^

``eagle4/qwen3_8_27b_best_recipe/specbench/run_specbench.sh`` produces these numbers for one draft at a time. It starts
SGLang on one GPU in the EAGLE-4 harness's ROCm image, waits for it, runs ``specbench.py`` against it and stops the
server. The image is built from ``docker/sglang-rocm.Dockerfile`` in the `EAGLE-4 repository
<https://github.com/eagle-hq/EAGLE-4>`_, as its ``docs/install.md`` describes; set ``IMG`` if your tag differs from
``eagle-4-sglang-rocm:0.1.0``. The first run downloads Spec-Bench's ``question.jsonl`` into ``OUT_DIR``.

.. code-block:: bash

   cd examples/experimental/speculative_decoding/eagle4/qwen3_8_27b_best_recipe/specbench
   export EAGLE4_CACHE=<the cache directory setup prepared>
   export TARGET=$EAGLE4_CACHE/models/Qwen3.8-27B OUT_DIR=$PWD/results

   # The draft with the stage-2 head, the published draft and the target alone, one GPU each.
   GPU=0 PORT=30001 bash run_specbench.sh ours <run dir>/release/draft_hf_stage2 &
   GPU=1 PORT=30002 bash run_specbench.sh published <Qwen3.8-27B-EAGLE4 dir> &
   GPU=2 PORT=30003 bash run_specbench.sh baseline none &
   wait

Each run writes ``<label>.json`` with the throughput and the accepted length overall and per category, plus every
generation. The speedup is a draft's ``overall.tok_per_s`` divided by the baseline's. ``--limit N`` runs only the first
``N`` questions, and ``--thinking`` turns the chat template's thinking mode on.
