#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Calibration data for LLM PTQ recipes."""

from __future__ import annotations

from typing import Any


def llm_calibration_loader(
    dataset: str, tokenizer: Any, num_samples: int, seq_len: int, batch_size: int, device: str
) -> Any:
    """Tokenized calibration batches of ``dataset`` (Quark's ``get_calib_dataloader`` names). Every
    requested sample is used: the last batch may be smaller (``drop_last=False``), so fewer samples
    than one batch still calibrate."""
    from quark.torch.utils.llm import get_calib_dataloader

    return get_calib_dataloader(
        dataset_name=dataset,
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_calib_data=num_samples,
        seqlen=seq_len,
        device=device,
        drop_last=False,
    )
