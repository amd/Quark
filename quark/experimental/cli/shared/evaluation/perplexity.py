#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Perplexity of an LLM on WikiText-2, as Quark's LLM examples report it."""

from __future__ import annotations

from typing import Any


def wikitext_perplexity(model: Any, tokenizer: Any, device: str) -> float:
    from datasets import load_dataset

    from quark.contrib.llm_eval import ppl_eval

    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    encoded = tokenizer("\n\n".join(test["text"]), return_tensors="pt")
    return float(ppl_eval(model, encoded, device).item())
