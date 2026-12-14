#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Datasets for quantization-aware training / distillation.

Every data producer is a :py:class:`TextSource`: it returns training texts. A :py:class:`Task` is one dataset plus its
formatter, a :py:class:`TaskTransform` (:py:class:`Cap`, :py:class:`NormalizeMath`, :py:class:`FewShot`) wraps a task and is a
task, and :py:class:`Pile`, :py:class:`WikiText` and :py:class:`SlimPajama` are general text. :py:class:`PackedDataset` packs
one source, or a shuffled pool of several, into fixed-length token windows, and :py:class:`MixtureDataset` blends
packed datasets by weight. Tasks are registered in ``tasks`` and selected by name or tag::

    from quark.torch.datasets import PILE, MixtureDataset, PackedDataset, tasks
    from quark.torch.datasets.builtin_tasks.math import GSM8K
    from quark.torch.datasets.transforms import Cap, NormalizeMath

    ds = PackedDataset.from_source(tokenizer, tasks["gsm8k"], 1024)
    ds = PackedDataset.from_source(tokenizer, NormalizeMath(Cap(GSM8K(), n=5000, seed=0)), 1024)
    ds = PackedDataset.from_sources(tokenizer, tasks.select("math", "arc"), 1024, seed=0)
    ds = MixtureDataset(
        [
            (PackedDataset.from_sources(tokenizer, tasks.select("math"), 1024), 0.5),
            (PackedDataset.from_source(tokenizer, PILE, 1024), 0.5),
        ]
    )
    ds = MixtureDataset.for_distillation(tokenizer, 1024, tasks=["math", "arc"], lm_ratio=0.5, seed=0)

Adding a task::

    from quark.torch.datasets import HFSource, Task, register

    @register
    class MyQA(Task):
        name = "my_qa"
        source = HFSource("org/my_qa")
        tags = frozenset({"qa"})

        def format(self, dataset):
            return [f"Question: {ex['q']}\\nAnswer: {ex['a']}\\n" for ex in dataset]
"""

from . import builtin_tasks  # noqa: F401  (registers the built-in tasks)
from ._types import PackedSample, Row, Seed
from .corpora import PILE, WIKITEXT, Pile, SlimPajama, WikiText
from .mixture import MixtureDataset
from .packed import PackedDataset
from .sources import HFSource, JsonlSource, RawSource
from .task import Task, TaskRegistry, TaskTransform, TextSource, register, tasks
from .transforms import Cap, FewShot, NormalizeMath

__all__ = [
    # core
    "TextSource",
    "Task",
    "TaskTransform",
    "TaskRegistry",
    "tasks",
    "register",
    # sources and outputs
    "RawSource",
    "HFSource",
    "JsonlSource",
    "PackedDataset",
    "PackedSample",
    "MixtureDataset",
    # transforms
    "Cap",
    "NormalizeMath",
    "FewShot",
    # corpora
    "Pile",
    "WikiText",
    "SlimPajama",
    "PILE",
    "WIKITEXT",
    # types
    "Row",
    "Seed",
]
