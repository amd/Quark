#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import torch

from quark.torch.export.utils import _fix_loaded_weights_key_mismatch


def test_loaded_weights_key_mismatch_matches_only_final_name() -> None:
    weights = {
        "layer.weight_scale_inv": torch.tensor(1),
        "layer.weight_scale": torch.tensor(2),
        "multi.weight_scale": torch.tensor(3),
        "multi.weight_scale_2": torch.tensor(4),
        "weight_scale": torch.tensor(5),
        "weight_scale_inv": torch.tensor(6),
        "weight_scale_prefix.weight_scale": torch.tensor(7),
    }

    result = _fix_loaded_weights_key_mismatch(weights, weight_format="real_quantized", custom_mode="quark")

    assert result is weights
    assert {key: value.item() for key, value in result.items()} == {
        "layer.weight_scale_inv": 1,
        "layer.weight_quantizer.scale": 2,
        "multi.weight_quantizer.0.scale": 3,
        "multi.weight_quantizer.1.scale": 4,
        "weight_quantizer.scale": 5,
        "weight_scale_inv": 6,
        "weight_scale_prefix.weight_quantizer.scale": 7,
    }
