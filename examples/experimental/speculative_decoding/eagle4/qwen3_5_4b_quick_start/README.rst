Qwen3.5-4B EAGLE-4 Quick Start
==============================

This directory owns the TorchSpec configuration for the dense EAGLE-4 draft of ``Qwen/Qwen3.5-4B``.
``run.sh`` delegates all orchestration to ``../../eagle3/common/run_all.sh``.

* ``runner_profile.yaml`` pins the TorchSpec revision and lists the assets below.
* ``qwen3_5_4b_quick_start_adapter.yaml`` holds the target-specific names and runtime settings.
* ``configs/qwen3_5_4b_eagle4_draft.json`` is the draft architecture, used as shipped.
* ``configs/qwen3_5_4b_eagle4.yaml`` is the TorchSpec training config.

The structure is that of ``../qwen3_8_27b_best_recipe``, scaled to the 4B target: a 2560-wide draft with 20 heads of 128
dimensions, tapping the full-attention layers 3, 15 and 27. The target ties its output head to the embedding, so the
profile reads the head from ``model.language_model.embed_tokens.weight``. The setup commands, the scope and the stage-2
tools are in ``docs/source/eagle4_quick_start.rst`` and ``docs/source/eagle4_best_recipe.rst``.
