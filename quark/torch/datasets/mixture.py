#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``MixtureDataset``: a weighted blend of packed datasets, and the task + general-text distillation recipe."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from quark.common.utils.log import ScreenLogger

from .corpora import Pile
from .packed import PackedDataset, pool_texts
from .task import Task, TextSource, make_rng
from .task import tasks as _registry

if TYPE_CHECKING:
    from ._types import Tokenizer

logger = ScreenLogger(__name__)

__all__ = ["MixtureDataset"]


class MixtureDataset(PackedDataset):
    """Blend packed datasets by weight, then shuffle.

    The first part is the anchor and is used in full. Every other part contributes
    ``int(len(anchor) * weight / anchor_weight)`` windows, capped at its own size. All parts must share ``seq_len``.

    :param parts: ``(dataset, weight)`` pairs; weights are relative and the anchor's must be positive.
    :param seed: Seed for the final shuffle; ``None`` uses the process-global torch RNG.
    :param max_samples: Keep only the first ``max_samples`` windows after shuffling.
    """

    def __init__(
        self, parts: Sequence[tuple[PackedDataset, float]], seed: int | None = None, max_samples: int | None = None
    ) -> None:
        if not parts:
            raise ValueError("MixtureDataset needs at least one (dataset, weight) part.")
        if any(w < 0 for _, w in parts) or parts[0][1] <= 0:
            raise ValueError("Weights must be non-negative and the first (anchor) weight must be positive.")
        if len({ds.seq_len for ds, _ in parts if len(ds)}) > 1:
            raise ValueError("All parts must have the same seq_len.")

        anchor, anchor_weight = parts[0]
        #: Windows taken from each part, in ``parts`` order.
        self.counts: list[int] = [len(anchor)]
        pieces = [anchor.input_ids]
        for ds, weight in parts[1:]:
            n = min(int(len(anchor) * weight / anchor_weight), len(ds))
            self.counts.append(n)
            pieces.append(ds.input_ids[:n])

        input_ids = torch.cat(pieces, dim=0)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        input_ids = input_ids[torch.randperm(len(input_ids), generator=generator)]
        if max_samples is not None and max_samples > 0:
            input_ids = input_ids[:max_samples]
        super().__init__(input_ids)

    @classmethod
    def for_distillation(
        cls,
        tokenizer: Tokenizer,
        seq_len: int,
        *,
        tasks: Sequence[str] | Sequence[Task] = ("all",),
        lm_ratio: float = 0.5,
        corpora: Sequence[TextSource] | None = None,
        max_per_task: int | None = None,
        seed: int | None = None,
        max_samples: int | None = None,
        skip_failed: bool = False,
    ) -> MixtureDataset:
        """Task-formatted data blended with general text, for distilling a quantized student from its teacher.

        The selected tasks are capped to ``max_per_task``, pooled, shuffled and packed. The ``corpora`` texts are
        concatenated into one general-text stream and packed. The task windows are the anchor; general text adds
        ``lm_ratio / (1 - lm_ratio)`` windows per task window.

        :param tasks: Task names / tags passed to :py:meth:`TaskRegistry.select` (e.g. ``["math", "arc"]``), or prepared
            tasks, e.g. ``[NormalizeMath(t) for t in tasks.select("math")]``.
        :param lm_ratio: Target fraction of general-text windows.
        :param corpora: General-text sources; defaults to ``[Pile(max_raw=30000)]``.
        :param max_per_task: Cap each task to this many texts (``None`` / ``0``: no cap).
        :param seed: Seed for the task caps / shuffle and the final mix; ``None`` uses the process-global RNGs.
        :param max_samples: Keep only the first ``max_samples`` windows of the mix.
        :param skip_failed: Log and skip tasks whose datasets fail to load, instead of raising.
        """
        if isinstance(tasks, str):
            raise TypeError(f"`tasks` must be a sequence, not the string {tasks!r}; e.g. tasks={tasks.split(',')!r}.")
        names = [t for t in tasks if isinstance(t, str)]
        if len(names) not in (0, len(tasks)):
            raise TypeError("`tasks` must be all names / tags or all Task instances, not a mix.")
        task_list = _registry.select(*names) if names else [t for t in tasks if isinstance(t, Task)]
        if corpora is None:
            corpora = [Pile(max_raw=30000)]

        task_texts = pool_texts(task_list, seed=make_rng(seed), max_per_task=max_per_task, skip_failed=skip_failed)
        task_ds = PackedDataset.from_texts(tokenizer, task_texts, seq_len)
        logger.info(f"[KD] Task text: {len(task_texts)} examples")

        lm_texts: list[str] = []
        for corpus in corpora:
            texts = corpus.load_texts()
            logger.info(f"[KD] {corpus.label}: {len(texts)} entries")
            lm_texts.extend(texts)
        lm_ds = PackedDataset.from_texts(tokenizer, lm_texts, seq_len)
        logger.info(f"[KD] Task chunks: {len(task_ds)}, LM chunks: {len(lm_ds)}")

        mix = cls([(task_ds, max(1.0 - lm_ratio, 0.01)), (lm_ds, lm_ratio)], seed=seed, max_samples=max_samples)
        n_task, n_lm = mix.counts
        logger.info(
            f"[KD] TaskMix final: {len(mix)} samples "
            f"(task={n_task}, lm={n_lm}, ratio={n_task / max(n_task + n_lm, 1):.1%} task)"
        )
        return mix
