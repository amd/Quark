#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from quark.common.config import BaseAlgoConfig


def test_base_algo_config_validate_composition_is_noop() -> None:
    config = BaseAlgoConfig()
    config.validate_composition([config], 0, quant_config=object())
