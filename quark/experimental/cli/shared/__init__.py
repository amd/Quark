#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Code shared by more than one recipe, and any recipe helper longer than 50 lines (QUARK-681 D2).

Recipes import from here inside ``run()``; these modules may import heavy packages
(torch, transformers, onnxruntime) because they are only loaded in the recipe environment.
Each subpackage is filled by the first recipe that needs it:

* ``calib_data``    calibration datasets and loaders
* ``model_loaders`` model and tokenizer loading
* ``quant_config``  scheme-name to config registries (replace if/elif ladders)
* ``export``        exporters (safetensors, ONNX, ...)
"""
