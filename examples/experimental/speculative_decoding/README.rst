.. Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

Speculative Decoding (EAGLE-3) on AMD Instinct
==============================================

Train an EAGLE-3 draft for any Hugging Face causal LM from scratch, export it to
a vLLM-loadable draft, deploy it with vLLM speculative decoding on ROCm, and
measure the speedup — end to end, on a single 8x AMD Instinct node.

Usage
-----

For the validated Qwen3-8B quick start, see
https://quark.docs.amd.com/latest/eagle3_quick_start.html.

For the portable large-model baseline and generic domain-manifest workflow, see
https://quark.docs.amd.com/latest/eagle3_best_recipe.html.

For EAGLE-4, see the Qwen3.5-4B quick start at
https://quark.docs.amd.com/latest/eagle4_quick_start.html and the Qwen3.8-27B best recipe at
https://quark.docs.amd.com/latest/eagle4_best_recipe.html.

For the Quark-native library API behind this feature, see
https://quark.docs.amd.com/latest/eagle3.html.

Layout
------

Canonical assets now live under ``eagle3/``:

* ``eagle3/common`` contains shared orchestration and utilities.
* ``eagle3/qwen3_8b_quick_start`` owns the validated Qwen3-8B configs.
* ``eagle3/minimax_m3_best_recipe`` contains the public large-model adapter,
  smoke manifest, and replaceable full-manifest template.
* ``eagle4/qwen3_5_4b_quick_start`` and ``eagle4/qwen3_8_27b_best_recipe`` own the EAGLE-4
  configs. They reuse ``eagle3/common`` for orchestration.

All orchestration lives under ``eagle3/common``. Invoke a profile through its own ``run.sh``, or through the
``quark.experimental.speculative_decoding`` CLI.

DSpark and DFlash2 (experimental)
---------------------------------

Qwen3-4B recipes train a cold-start block draft with TorchSpec ``076a738``
and serve it with vLLM at a fixed K=7 for non-thinking traffic:

* ``dspark/qwen3_4b_quick_start`` is the DSpark recipe (vLLM method
  ``dspark``).
* ``dspark/qwen3_8_27b_best_recipe`` is a DSpark recipe for the hybrid
  ``Qwen/Qwen3.8-27B`` target on the whole Tulu 3 SFT mixture
  (``recipes/dspark_qwen3_8_27b_tulu3.yaml``).
* ``dflash2/qwen3_4b_quick_start`` is an experimental open-source
  full-attention DFlash2 recipe (vLLM method ``dflash``).
* ``dflash2/qwen3_8_27b_best_recipe`` applies the DFlash2 pipeline to a local
  BF16 Qwen3.8-27B target (``recipes/dflash2_qwen3_8_27b.yaml``).
* ``dflash_family/common`` holds the image, data, export and benchmark assets
  they use.

The Python package sequences its phases (``--config`` with
``recipes/dspark_qwen3_4b.yaml`` or ``recipes/dflash2_qwen3_4b.yaml``); the
profile's ``run.sh`` only forwards to it.

License
-------

Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved. SPDX-License-Identifier: MIT.
