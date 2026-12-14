#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""General-text corpora (Pile, WikiText-2, SlimPajama): ``TextSource``\\ s with no task formatting."""

from __future__ import annotations

from . import _hub
from .task import TextSource

__all__ = ["Pile", "WikiText", "SlimPajama", "PILE", "WIKITEXT"]


class Pile(TextSource):
    """``mit-han-lab/pile-val-backup`` (validation), first ``max_raw`` rows (``None`` / ``0``: all rows)."""

    name = "pile"
    display_name = "Pile"
    tags = frozenset({"general_text"})

    def __init__(self, max_raw: int | None = 50000) -> None:
        self.max_raw = max_raw

    def load_texts(self) -> list[str]:
        raw = _hub.load_dataset("mit-han-lab/pile-val-backup", split="validation")
        if self.max_raw and len(raw) > self.max_raw:
            raw = raw.select(range(self.max_raw))
        return list(raw["text"])


class WikiText(TextSource):
    """WikiText-2 (raw) split ``split`` (``"train"``, ``"validation"`` or ``"test"``)."""

    name = "wikitext"
    display_name = "WikiText-2"
    tags = frozenset({"general_text"})

    def __init__(self, split: str = "test") -> None:
        self.split = split

    def load_texts(self) -> list[str]:
        return list(_hub.load_dataset("wikitext", "wikitext-2-raw-v1", split=self.split)["text"])


class SlimPajama(TextSource):
    """First ``max_raw`` rows of ``DKYoon/SlimPajama-6B`` (train), streamed so the full set is never downloaded."""

    name = "slimpajama_stream"
    display_name = "SlimPajama"
    tags = frozenset({"general_text"})

    def __init__(self, max_raw: int = 30000) -> None:
        self.max_raw = max_raw

    def load_texts(self) -> list[str]:
        stream = _hub.load_dataset("DKYoon/SlimPajama-6B", split="train", streaming=True)
        texts: list[str] = []
        for i, ex in enumerate(stream):
            if i >= self.max_raw:
                break
            texts.append(ex["text"])
        return texts


PILE = Pile()
WIKITEXT = WikiText()
