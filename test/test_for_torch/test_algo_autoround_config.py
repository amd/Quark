#
# Copyright (C) 2024 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import unittest

from quark.torch.quantization.config.config import AutoRoundConfig


class TestAutoRoundConfig(unittest.TestCase):
    def test_defaults_match_paper(self):
        cfg = AutoRoundConfig()
        self.assertEqual(cfg.name, "autoround")
        self.assertEqual(cfg.iters, 200)
        self.assertEqual(cfg.lr, 1.0 / 200)
        self.assertTrue(cfg.enable_minmax_tuning)
        self.assertEqual(cfg.minmax_lr, 1.0 / 200)

    def test_roundtrip_from_dict(self):
        cfg = AutoRoundConfig.from_dict({"name": "autoround", "iters": 50})
        self.assertEqual(cfg.iters, 50)
        self.assertEqual(cfg.name, "autoround")


class TestAutoRoundRegistration(unittest.TestCase):
    def test_processor_registered_for_blockwise_tuning_algo(self):
        from quark.experimental.torch.autoround.autoround import AutoRoundProcessor
        from quark.torch.algorithm.api import _get_blockwise_processor_map

        self.assertIs(_get_blockwise_processor_map()["autoround"], AutoRoundProcessor)

    def test_processor_registered_for_standard_quant_algo(self):
        # The standard QConfig/ModelQuantizer.quantize_model() path (LLMTemplate, quark-cli)
        # looks "autoround" up through get_processor with 3 constructor args (QUARK-1985).
        from quark.experimental.torch.autoround.autoround import AutoRoundQuantProcessor
        from quark.torch.algorithm.api import get_processor

        self.assertIs(get_processor("autoround"), AutoRoundQuantProcessor)


if __name__ == "__main__":
    unittest.main()
