#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Core abstractions: ``TextSource``, ``Task``, ``TaskTransform`` and the ``tasks`` registry.

Everything that produces training text is a :py:class:`TextSource`: it returns a ``list[str]`` from
``load_texts``. Turning texts into a dataset is the dataset's job, e.g.
:py:meth:`PackedDataset.from_source <quark.torch.datasets.packed.PackedDataset.from_source>`.

- :py:class:`Task`: one dataset, i.e. a :py:class:`RawSource` plus a ``format`` that turns rows into texts.
- :py:class:`TaskTransform`: a ``Task`` that wraps another ``Task`` and rewrites its texts, so transforms nest.
- :py:class:`TaskRegistry`: registered ``Task`` classes, selectable by name or tag (singleton ``tasks``).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from typing import TypeVar

from ._types import Row, Seed
from .sources import RawSource

__all__ = ["TextSource", "Task", "TaskTransform", "TaskRegistry", "tasks", "register", "make_rng"]


def make_rng(seed: Seed) -> random.Random:
    """Resolve a ``Seed`` to a ``random.Random``.

    ``None`` returns the process-global RNG behind ``random.shuffle``; an ``int`` returns a fresh seeded RNG; a
    ``random.Random`` is returned as-is.
    """
    if seed is None:
        return random.random.__self__  # type: ignore[attr-defined,no-any-return]
    if isinstance(seed, random.Random):
        return seed
    return random.Random(seed)


class TextSource(ABC):
    """Anything that produces a list of training texts."""

    #: Registry key / short identifier.
    name: str = ""
    #: Human-readable name used in logs (defaults to ``name``).
    display_name: str = ""
    #: Free-form labels used for selection (``"math"``, ``"superglue"``, ...).
    tags: frozenset[str] = frozenset()

    @property
    def label(self) -> str:
        return self.display_name or self.name

    @abstractmethod
    def load_texts(self) -> list[str]: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class Task(TextSource):
    """One dataset: a typed ``source`` plus a ``format`` that turns its rows into training texts.

    Subclasses set ``name``, ``source`` and ``tags`` as class attributes, implement ``format``, and are added to
    the registry with ``@register``. Registered tasks must be constructible without arguments.
    """

    source: RawSource

    @abstractmethod
    def format(self, dataset: Iterable[Row]) -> list[str]: ...

    def load_texts(self) -> list[str]:
        return self.format(self.source.load())


class TaskTransform(Task):
    """A :py:class:`Task` that wraps another ``Task`` and rewrites its texts. Composes because it is a ``Task``."""

    def __init__(self, base: Task) -> None:
        self.base = base
        self.name = base.name
        self.display_name = base.display_name
        self.tags = base.tags
        self.source = base.source

    @abstractmethod
    def transform(self, texts: list[str]) -> list[str]: ...

    def format(self, dataset: Iterable[Row]) -> list[str]:
        return self.transform(self.base.format(dataset))

    def load_texts(self) -> list[str]:
        return self.transform(self.base.load_texts())

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.base!r})"


T = TypeVar("T", bound=Task)


class TaskRegistry:
    """Registered :py:class:`Task` classes, in registration order, selectable by name or tag."""

    def __init__(self) -> None:
        self._classes: dict[str, type[Task]] = {}

    def add(self, cls: type[T]) -> type[T]:
        """Register a ``Task`` subclass (use as the ``@register`` class decorator)."""
        if not cls.name:
            raise ValueError(f"{cls.__qualname__} must set a non-empty `name` to be registered.")
        if cls.name in self._classes:
            raise ValueError(f"Task '{cls.name}' is already registered (by {self._classes[cls.name].__qualname__}).")
        self._classes[cls.name] = cls
        return cls

    def get_class(self, name: str) -> type[Task]:
        try:
            return self._classes[name]
        except KeyError:
            raise KeyError(f"Unknown task '{name}'. Registered tasks: {sorted(self._classes)}") from None

    def __getitem__(self, name: str) -> Task:
        """A default-configured instance of the task registered as ``name``."""
        return self.get_class(name)()

    def __contains__(self, name: object) -> bool:
        return name in self._classes

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)

    def names(self, tag: str | None = None) -> list[str]:
        """Registered task names in registration order, optionally only those carrying ``tag``."""
        return [n for n, c in self._classes.items() if tag is None or tag in c.tags]

    def select(self, *selection: str) -> list[Task]:
        """Default instances of the tasks matching ``selection``, in registration order.

        Each argument is one task name or tag (case-insensitive), e.g. ``select("math", "arc")``; ``"all"`` selects
        every task. Parse CLI lists before calling: ``select(*args.task_include.split(","))``. Raises ``ValueError`` on
        an empty selection or an unknown name or tag.
        """
        wanted = {s.strip().lower() for s in selection if s.strip()}
        if not wanted:
            raise ValueError('No tasks selected; pass task names / tags, or "all".')
        if "all" in wanted:
            return [c() for c in self._classes.values()]
        known = set(self._classes).union(*(c.tags for c in self._classes.values()))
        unknown = wanted - known
        if unknown:
            hint = (
                " Pass names as separate arguments, not one comma-separated string."
                if any("," in u for u in unknown)
                else ""
            )
            raise ValueError(
                f"Unknown tasks or tags {sorted(unknown)}. Registered tasks: {sorted(self._classes)}.{hint}"
            )
        return [c() for c in self._classes.values() if c.name in wanted or c.tags & wanted]


#: The global task registry.
tasks = TaskRegistry()
#: Class decorator registering a ``Task`` subclass in ``tasks``.
register = tasks.add
