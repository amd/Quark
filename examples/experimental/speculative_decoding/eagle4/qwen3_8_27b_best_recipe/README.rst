Qwen3.8-27B EAGLE-4 Best Recipe
===============================

This directory owns the TorchSpec configuration for the dense EAGLE-4 draft of ``Qwen/Qwen3.8-27B``.
``run.sh`` delegates all orchestration to ``../../eagle3/common/run_all.sh``.

* ``runner_profile.yaml`` pins the TorchSpec revision and lists the assets below.
* ``qwen3_8_27b_best_recipe_adapter.yaml`` holds the target-specific names and runtime settings.
* ``configs/qwen3_8_27b_eagle4_draft.json`` is the draft architecture, used as shipped.
* ``configs/qwen3_8_27b_eagle4.yaml`` is the TorchSpec training config.
* ``specbench/`` runs Spec-Bench on an exported draft through SGLang and the EAGLE-4 harness (see the "Running
  Spec-Bench" section of ``docs/source/eagle4_best_recipe.rst``).

The profile needs its own cache directory, because it pins a different TorchSpec revision from the EAGLE-3
profiles. The full setup and run commands, the scope and what is not yet verified are in
``docs/source/eagle4_best_recipe.rst``.

Stage 2 (candidate head) tools
------------------------------

EAGLE-4 serves a draft with a low-rank *candidate head*: ``A (B h)`` scores the whole vocabulary, the best ``K`` tokens
are rescored by the dense ``lm_head``, and only those enter the draft's softmax. The tools below train that head on top of
an exported stage-1 draft. They are standalone, run in the runner image on at most four GPUs (``stage2.sh`` defaults to
GPUs 0-3). They run as the optional Phase 3b of ``run.sh`` when ``STAGE2=1`` (recipe: ``candidate_head.enabled``), or one by one as
described below.

``../../eagle3/common/scripts/stage2_cache.sh``
  Fills TorchSpec's eval cache with the target's hidden states for N stage-1 training rows (two GPUs extract, two run
  TorchSpec's trainer for one step). About 40 KB per token, so a 4,096-row cache is roughly 250 GB.

``../../eagle3/common/scripts/stage2_eval.py``
  Scores a head on a held-out cache: top-1 recall among the ``k`` best candidates (ties count against the head), the dense
  head's probability mass inside the shortlist, and the acceptance the draft would get from the shortlist next to the dense
  draft's own (``simulated_acc_len``, as TorchSpec reports it). ``--head svd`` is the untrained baseline.

``../../eagle3/common/scripts/stage2_train.py``
  Trains only the two factors, from a truncated SVD of the dense head, with the rest of the drafter frozen. The loss is the
  forward KL from the dense head's softmax to the low-rank head's softmax at every TTT depth, weighted as in stage 1.

``../../eagle3/common/scripts/stage2_export.py``
  Copies the stage-1 tensors unchanged, adds ``efficient_lm_head.weight`` and ``efficient_lm_head_down_proj.weight`` in bf16
  and ``efficient_lm_head_config`` to the config, and checks the result against the EAGLE-4 harness's export contract.

Run any of the Python tools with ``EX_DIR=<stage-1 run dir> CACHE_DIR=<eagle4 cache> bash ../../eagle3/common/scripts/stage2.sh <tool>
[arguments]``. The evaluator reproduces the published numbers when pointed at the published draft: on this profile's held-out
cache, an SVD head at rank 128 reaches 91.0 percent top-1 recall in 128 candidates against the paper's 91.5, and the
published trained head reaches 99.2 percent.
