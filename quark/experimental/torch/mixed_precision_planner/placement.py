#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import argparse

import torch

MULTI_GPU_CHOICES = ("auto", "balanced")


def add_multi_gpu_argument(parser: argparse.ArgumentParser, *, default: str | None = "auto") -> None:
    """Register ``--multi-gpu`` with the planner's shared choices and help text."""
    parser.add_argument(
        "--multi-gpu",
        choices=MULTI_GPU_CHOICES,
        default=default,
        help="How to shard the HF model over all visible GPUs by layer (select them with HIP_VISIBLE_DEVICES). "
        "Ignored with --device cpu.",
    )


def resolve_multi_gpu(multi_gpu: str, device: str) -> str | None:
    """Map the ``--multi-gpu`` choice to ``get_model``'s ``multi_gpu`` argument.

    On a GPU ``device`` the model is sharded over every visible GPU (select them with ``HIP_VISIBLE_DEVICES``) and
    ``device`` only decides which card the inputs go to. ``--device cpu`` keeps the whole model on the CPU.
    """
    return multi_gpu if torch.device(device).type == "cuda" else None


__all__ = ["MULTI_GPU_CHOICES", "add_multi_gpu_argument", "resolve_multi_gpu"]
