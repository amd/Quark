#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The ``torch-llm-ptq`` subcommand: its recipes live next to this file."""

from __future__ import annotations

import argparse

from quark.experimental.cli.core.recipe_command import RecipeCommand


class TorchLLMPTQCommand(RecipeCommand):
    """``quark-cli torch-llm-ptq <recipe> ...``. Without a recipe name the flat command runs, for the
    models that have no recipe yet; a model whose recipe exists is refused there and pointed to it."""

    name = "torch-llm-ptq"
    help = "PyTorch LLM Post-Training Quantization"
    legacy = "quark.experimental.cli.torch_llm_ptq:TorchLLM_PTQ_CLI"
    migrated = {"llama": "llama"}  # model_type -> recipe; deleted with the flat command

    @classmethod
    def flat_model_type(cls, flat_args: argparse.Namespace) -> str | None:
        """The ``model_type`` in the ``config.json`` of the flat command's ``--model_dir``."""
        from quark.experimental.cli.shared.model_loaders.hf import config_model_type

        model_dir = getattr(flat_args, "model_dir", None)
        return config_model_type(model_dir) if model_dir else None
