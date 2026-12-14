.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

EAGLE-4 Example Profiles
========================

``qwen3_5_4b_quick_start``
  Small entry point: the dense EAGLE-4 draft for ``Qwen/Qwen3.5-4B``.

``qwen3_8_27b_best_recipe``
  Full-size recipe: the dense draft for ``Qwen/Qwen3.8-27B`` and its optional
  low-rank candidate head (stage 2).

Each profile directory holds a thin ``run.sh`` that selects its assets and
delegates to ``../eagle3/common/run_all.sh``: the orchestration, scripts and
Docker image are shared with the EAGLE-3 profiles, and only the profiles live
here. Both profiles pin the same TorchSpec revision and so share one cache
directory. See https://quark.docs.amd.com/latest/eagle4_quick_start.html and
https://quark.docs.amd.com/latest/eagle4_best_recipe.html.
