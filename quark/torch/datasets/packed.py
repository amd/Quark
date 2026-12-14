#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``PackedDataset``: tokenized fixed-length windows, the only thing a Trainer sees."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch.utils.data import Dataset

from quark.common.utils.log import ScreenLogger

from ._types import PackedSample, Seed
from .task import make_rng
from .transforms import cap_texts

if TYPE_CHECKING:
    from ._types import Tokenizer
    from .task import TextSource

logger = ScreenLogger(__name__)

__all__ = ["PackedDataset", "pool_texts"]


class PackedDataset(Dataset[PackedSample]):
    """Rows of ``input_ids`` (``LongTensor[num_windows, seq_len]``); each item is ``{"input_ids", "labels"}``."""

    def __init__(self, input_ids: torch.Tensor) -> None:
        super().__init__()
        self.input_ids = input_ids

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> PackedSample:
        ids = self.input_ids[idx]
        return {"input_ids": ids, "labels": ids.clone()}

    @staticmethod
    def pack(tokenizer: Tokenizer, text: str, seq_len: int) -> torch.Tensor:
        """Tokenize ``text`` as one stream and cut it into ``[n, seq_len]`` windows (the tail is dropped)."""
        ids = tokenizer(text, return_attention_mask=False, return_tensors="pt")["input_ids"].squeeze(0)
        n = (ids.shape[0] // seq_len) * seq_len
        return ids[:n].view(-1, seq_len)  # type: ignore[no-any-return]

    @classmethod
    def from_texts(
        cls, tokenizer: Tokenizer, texts: Iterable[str], seq_len: int, max_samples: int | None = None
    ) -> PackedDataset:
        """Join ``texts`` with blank lines, tokenize, and pack into ``seq_len`` windows (first ``max_samples``)."""
        windows = cls.pack(tokenizer, "\n\n".join(texts), seq_len)
        if max_samples is not None and max_samples > 0:
            windows = windows[:max_samples]
        return cls(windows)

    @classmethod
    def from_source(
        cls, tokenizer: Tokenizer, source: TextSource, seq_len: int, max_samples: int | None = None
    ) -> PackedDataset:
        """Pack one source's texts in source order (not shuffled; wrap it in :py:class:`Cap` for a random subset)."""
        return cls.from_texts(tokenizer, source.load_texts(), seq_len, max_samples)

    @classmethod
    def from_sources(
        cls,
        tokenizer: Tokenizer,
        sources: Iterable[TextSource],
        seq_len: int,
        max_samples: int | None = None,
        *,
        seed: Seed = None,
        max_per_task: int | None = None,
        skip_failed: bool = False,
    ) -> PackedDataset:
        """Pool several sources' texts, shuffle them, and pack, e.g. ``from_sources(tok, tasks.select("math"), 1024)``.

        Unlike :py:meth:`from_source`, the texts are shuffled, so windows mix examples from different sources. See
        ``pool_texts`` for ``seed``, ``max_per_task`` and ``skip_failed``.
        """
        texts = pool_texts(sources, seed=seed, max_per_task=max_per_task, skip_failed=skip_failed)
        return cls.from_texts(tokenizer, texts, seq_len, max_samples)


def pool_texts(
    sources: Iterable[TextSource],
    *,
    seed: Seed = None,
    max_per_task: int | None = None,
    skip_failed: bool = False,
) -> list[str]:
    """The texts :py:meth:`PackedDataset.from_sources` packs: each source capped to ``max_per_task``, pooled, shuffled.

    One RNG (from ``seed``) draws the per-source caps, in ``sources`` order, and then the final shuffle, so a seeded
    pool depends on the order of ``sources``.

    :param max_per_task: Cap each source to this many texts (``None`` / ``0``: no cap).
    :param skip_failed: Log and skip a source whose loading raises, instead of propagating the error.
    """
    rng = make_rng(seed)
    out: list[str] = []
    for source in sources:
        try:
            texts = source.load_texts()
        except Exception as e:
            if not skip_failed:
                raise
            logger.info(f"[KD]   {source.label}: skipped ({e})")
            continue
        if max_per_task:
            texts = cap_texts(texts, max_per_task, rng)
        logger.info(f"[KD]   {source.label}: {len(texts)} examples")
        out.extend(texts)
    rng.shuffle(out)
    return out
