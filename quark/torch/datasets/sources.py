#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Typed origins of raw rows: a Hugging Face dataset split or a local JSONL file."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

from . import _hub
from ._types import Row

__all__ = ["RawSource", "HFSource", "JsonlSource"]


class RawSource(ABC):
    """Where a :py:class:`~quark.torch.datasets.task.Task` gets its rows from. Knows nothing about formatting."""

    @abstractmethod
    def load(self) -> Iterable[Row]: ...


@dataclass(frozen=True)
class HFSource(RawSource):
    """A Hugging Face dataset split, loaded with ``datasets.load_dataset(path[, config], split=split)``."""

    path: str
    config: str | None = None
    split: str = "train"

    def load(self) -> Iterable[Row]:
        args = (self.path, self.config) if self.config else (self.path,)
        return _hub.load_dataset(*args, split=self.split)  # type: ignore[no-any-return]


@dataclass(frozen=True)
class JsonlSource(RawSource):
    """A local JSONL file, one JSON object per line.

    :param path: File path. Resolved under ``$QUARK_ROOT`` when ``under_quark_root`` is set.
    :param max_lines: Read at most this many lines (blank and malformed lines count toward it, and are skipped).
    :param under_quark_root: Resolve ``path`` relative to ``$QUARK_ROOT`` at load time.
    """

    path: str | os.PathLike[str]
    max_lines: int | None = None
    under_quark_root: bool = False

    def load(self) -> list[Row]:
        path = _hub.quark_root_file(os.fspath(self.path)) if self.under_quark_root else self.path
        rows: list[Row] = []
        with open(path) as f:
            for i, line in enumerate(f):
                if self.max_lines is not None and i >= self.max_lines:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows
