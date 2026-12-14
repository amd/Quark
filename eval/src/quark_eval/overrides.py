# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Overrides: change any field of the config for one run, from the command line
(``-O <dotted-path>=<value>``) or from Python (``EvalRequest.load(config, overrides={path: value})``).

An override edits the loaded config before it is validated, so the request quark-eval runs
is the one it validated and records. The path reaches any node: ``output_dir``,
``services.main.engine.url``, ``workloads.0.args.num_fewshot``. A list item is chosen by
position (``workloads.0`` or ``workloads[0]``) or by a field (``workloads[backend=lm-eval]``,
``workloads[id=qwen-8b]``), which must match exactly one item (a workload's ``id`` matches
ignoring case, as ids are unique ignoring case). On the command line the value
is inline YAML: ``0.7``, ``true``, ``[a, b]``, ``{k: v}``; quote one that must stay a string
(``'"0"'``). From Python it is the value itself.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import yaml

from .errors import ConfigError, FieldError, OverrideReplacedWarning

REDACTED = "<not recorded>"


Source = Literal["cli", "api"]
"""Who changed a field: the command line, or Python code."""


class OverrideError(ConfigError):
    """An override that cannot be parsed or does not reach a node of the config."""


def _render(steps: Sequence[str]) -> str:
    return "".join(step if step.startswith("[") else f".{step}" for step in steps).lstrip(".")


class Secrets:
    """The config values that are secrets, so they are neither shown nor written: an ``api_key``,
    and an ``env`` entry whose name has KEY, TOKEN, SECRET or PASSWORD in it.

    TODO(QUARK-1497): secrets inside verbatim lists (``--api-key`` in an engine's ``args`` or a
    workload's ``extra_args``) are not found; command-line secret redaction is its own design.
    """

    KEYS = frozenset({"api_key"})
    ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD")

    @classmethod
    def env_name(cls, name: str) -> bool:
        """True for an environment variable named like a secret (``HF_TOKEN``)."""
        return any(marker in name.upper() for marker in cls.ENV_MARKERS)

    @classmethod
    def at(cls, where: Sequence[str]) -> bool:
        """True when the value at the path ``where`` is a secret."""
        if not where:
            return False
        return where[-1] in cls.KEYS or (len(where) > 1 and where[-2] == "env" and cls.env_name(where[-1]))

    @classmethod
    def masked(cls, value: Any, where: Sequence[str] = ()) -> Any:
        """``value``, found at ``where``, with every secret in it shown as ``REDACTED``."""
        if value is not None and cls.at(where):
            return REDACTED
        if isinstance(value, dict):
            return {k: cls.masked(v, (*where, str(k))) for k, v in value.items()}
        if isinstance(value, list):
            return [cls.masked(v, (*where, f"[{i}]")) for i, v in enumerate(value)]
        return value

    @classmethod
    def drop(cls, value: Any, where: Sequence[str] = ()) -> list[str]:
        """Remove every secret from ``value`` in place; the paths removed."""
        dropped = []
        if isinstance(value, dict):
            for key in list(value):
                path = (*where, str(key))
                if value[key] is not None and cls.at(path):
                    del value[key]
                    dropped.append(_render(path))
                else:
                    dropped += cls.drop(value[key], path)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                dropped += cls.drop(item, (*where, f"[{i}]"))
        return dropped


class Step(ABC):
    """One step of an override path."""

    @abstractmethod
    def index_in(self, items: list[Any], where: list[str]) -> int:
        """The position this step picks in the list at ``where``."""

    @abstractmethod
    def render(self) -> str: ...


@dataclass(frozen=True)
class Key(Step):
    """A mapping key; all digits, it is also a list position (``workloads.0``)."""

    name: str

    def index_in(self, items: list[Any], where: list[str]) -> int:
        if not self.name.isdigit():
            raise OverrideError(
                f"{_render(where)} is a list: pick an item with [<n>], [backend=...] or [id=...], not .{self.name}"
            )
        return Index(int(self.name)).index_in(items, where)

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class Index(Step):
    """``[<n>]``: a list position, from 0."""

    index: int

    def index_in(self, items: list[Any], where: list[str]) -> int:
        if self.index >= len(items):
            raise OverrideError(f"{_render(where)}[{self.index}] is out of range: {_render(where)} has {len(items)}")
        return self.index

    def render(self) -> str:
        return f"[{self.index}]"


@dataclass(frozen=True)
class Match(Step):
    """``[<field>=<value>]``: the one list item whose field has that value. A workload's
    ``id`` is the one it gets: the one it was given, or its backend's name when it is that
    backend's only workload. A numbered default (``lm-eval-2``) is refused: it follows config
    order like an index, so adding a workload would silently retarget the override."""

    field: str
    value: str

    def index_in(self, items: list[Any], where: list[str]) -> int:
        values = self._values(items, where)
        same = self._equal(items, where)
        found = [i for i, value in enumerate(values) if value is not None and same(value, self.value)]
        if len(found) == 1:
            self._check_stable(items, where, found[0])
            return found[0]
        selector = f"{_render(where)}{self.render()}"
        if not found:
            known = ", ".join(sorted({v for v in values if v is not None})) or "none"
            raise OverrideError(f"{selector} matches nothing; {self.field} values: {known}")
        matches = ", ".join(f"{_render(where)}[{i}]" for i in found)
        raise OverrideError(f"{selector} matches {matches}; use an index or [id=…]")

    def _check_stable(self, items: list[Any], where: list[str], index: int) -> None:
        """Refuse a workload picked by a numbered default id: like ``[<n>]``, it moves when a
        workload of that backend is added or reordered, while looking like a stable name."""
        if not self._selects_workload_ids(items, where):
            return
        item = items[index]
        if item.get("id") is None and not self._equal(items, where)(self.value, str(item.get("backend"))):
            raise OverrideError(
                f"{_render(where)}{self.render()} is a default id: it follows config order, like "
                f"{_render(where)}[{index}], so adding or reordering {item.get('backend')} workloads retargets it. "
                f"Give the workload an id: in the config, or pick it by position: {_render(where)}[{index}]"
            )

    def _selects_workload_ids(self, items: list[Any], where: list[str]) -> bool:
        return where == ["workloads"] and self.field == "id" and all(isinstance(i, dict) for i in items)

    def _equal(self, items: list[Any], where: list[str]) -> Callable[[str, str], bool]:
        """How this selector compares a value with the one it names. Workload ids are unique
        ignoring case (``Foo`` and ``foo`` share a directory on macOS and Windows), so ``[id=foo]``
        selects ``Foo`` and still selects exactly one; any other field compares exactly."""
        if self._selects_workload_ids(items, where):
            return lambda a, b: a.casefold() == b.casefold()
        return lambda a, b: a == b

    def _values(self, items: list[Any], where: list[str]) -> list[str | None]:
        if self._selects_workload_ids(items, where):
            from .config import EvalRequest

            return list(EvalRequest.workload_ids([(str(i.get("backend")), i.get("id")) for i in items]))
        return [None if not isinstance(i, dict) or i.get(self.field) is None else str(i[self.field]) for i in items]

    def render(self) -> str:
        return f"[{self.field}={self.value}]"


@dataclass(frozen=True)
class Override:
    """One field set for a run: ``-O <path>=<value>`` on the command line, or ``{path: value}``
    from Python. ``label`` names it in errors; ``text`` is the ``-O`` as typed, for one from the
    command line."""

    label: str
    path: tuple[Step, ...]
    value: Any
    text: str | None = None

    @classmethod
    def at(cls, path: str, value: Any, *, label: str | None = None) -> Override:
        """Set ``path`` to ``value``, a Python value used as is."""
        label = label or f"override {path!r}"
        try:
            return cls(label, cls._path(path), value)
        except OverrideError as exc:
            raise OverrideError(f"{label}: {exc}") from None

    @classmethod
    def parse(cls, text: str) -> Override:
        """Split at the first ``=`` outside brackets, so a selector keeps its ``=`` and the
        value keeps any of its own; parse the value as inline YAML."""
        split = cls._split(text)
        try:
            path = cls._path(text[:split])
            value = yaml.safe_load(text[split + 1 :])
        except (OverrideError, yaml.YAMLError) as exc:
            raise OverrideError(f"{cls.shown(text)}: {exc}") from None
        return cls(cls.shown(text), path, value, text)

    @staticmethod
    def shown(text: str) -> str:
        """``-O`` and its text as typed, in quotes. Not ``repr``, which would double each
        backslash of a Windows path."""
        quote = '"' if "'" in text and '"' not in text else "'"
        return f"-O {quote}{text}{quote}"

    @classmethod
    def _split(cls, text: str) -> int:
        """The position of the first ``=`` outside brackets."""
        depth = 0
        for i, char in enumerate(text):
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
            elif char == "=" and depth == 0:
                if i == 0:
                    break
                return i
        if depth > 0:
            raise OverrideError(f"{cls.shown(text)}: unclosed '['")
        raise OverrideError(f"{cls.shown(text)}: expected <path>=<value>, e.g. workloads.0.args.limit=10")

    def quoted(self, value: str | None = None) -> str | None:
        """This ``-O`` with its value in double quotes, so YAML reads it as a string, or ``value``
        in its place (a placeholder for a secret); None for an override from Python, whose value
        is not YAML."""
        if self.text is None:
            return None
        split = self._split(self.text)
        return f'{self.text[:split]}="{self.text[split + 1 :] if value is None else value}"'

    def reported(self) -> str:
        """The label for a message that outlives the call (a warning kept in ``request.warnings``,
        printed to stderr): an ``-O`` as typed, but with each secret value it sets, even inside a
        mapping, shown as ``Secrets`` shows it. An override from Python has no value in its label."""
        if self.text is None:
            return self.label
        where = [step.name if isinstance(step, Key) else step.render() for step in self.path]
        masked = Secrets.masked(self.value, where)
        if _same(masked, self.value):
            return self.label
        return self.shown(f"{self.text[: self._split(self.text)]}={_flow(masked)}")

    @staticmethod
    def _path(key: str) -> tuple[Step, ...]:
        steps: list[Step] = []
        i = 0
        while i < len(key):
            if key[i] == "[":
                end = key.find("]", i)
                if end < 0:
                    raise OverrideError(f"unclosed '[' in {key!r}")
                inner = key[i + 1 : end]
                if inner.isdigit():
                    steps.append(Index(int(inner)))
                elif "=" in inner and inner.split("=", 1)[0] and inner.split("=", 1)[1]:
                    field, value = inner.split("=", 1)
                    steps.append(Match(field, value))
                else:
                    raise OverrideError(f"[{inner}] in {key!r} is not [<n>] or [<field>=<value>]")
                i = end + 1
                if i < len(key) and key[i] == ".":
                    i += 1
                continue
            end = min((j for j in (key.find(".", i), key.find("[", i)) if j >= 0), default=len(key))
            if end == i:
                raise OverrideError(f"empty key in {key!r}")
            steps.append(Key(key[i:end]))
            i = end + 1 if end < len(key) and key[end] == "." else end
        if not steps:
            raise OverrideError("empty path")
        return tuple(steps)

    def apply(self, data: dict[str, Any]) -> str:
        """Set the value at the path in ``data``, creating missing mappings on the way, and
        return the field it set, a selector resolved to its index (``workloads[0].tasks``)."""
        node: Any = data
        where: list[str] = []
        for n, step in enumerate(self.path):
            last = n == len(self.path) - 1
            try:
                if isinstance(node, dict):
                    if not isinstance(step, Key):
                        raise OverrideError(
                            f"{_render(where) or 'the config'} is a mapping: use .<key>, not {step.render()}"
                        )
                    if last:
                        node[step.name] = copy.deepcopy(self.value)
                        return _render([*where, step.name])
                    if node.get(step.name) is None:
                        if not isinstance(self.path[n + 1], Key):
                            raise OverrideError(
                                f"{_render([*where, step.name])} is not set, so it has no items to pick"
                            )
                        node[step.name] = {}
                    node = node[step.name]
                    where.append(step.name)
                elif isinstance(node, list):
                    index = step.index_in(node, where)
                    if last:
                        node[index] = copy.deepcopy(self.value)
                        return _render([*where, f"[{index}]"])
                    node = node[index]
                    where.append(f"[{index}]")
                else:
                    raise OverrideError(f"{_render(where)} is {node!r}, which has no {step.render()}")
            except OverrideError as exc:
                raise OverrideError(f"{self.label}: {exc}") from None
        raise AssertionError("unreachable: a path has at least one step")  # pragma: no cover


OverridesLike: TypeAlias = "Overrides | Mapping[str, Any] | Iterable[tuple[str, Any]] | None"
"""What ``EvalRequest.load`` and friends take: ``{path: value}``, ``(path, value)`` pairs (to set
one path twice, in order), or ``Overrides``."""


class Overrides:
    """The overrides of one run, applied in order: a later one wins."""

    def __init__(self, items: Iterable[Override] = ()) -> None:
        self.items = list(items)

    @classmethod
    def parse(cls, texts: Iterable[str]) -> Overrides:
        """Command-line ``-O <path>=<value>`` texts."""
        return cls(Override.parse(text) for text in texts)

    @classmethod
    def of(cls, overrides: OverridesLike) -> Overrides:
        """Overrides from any of the forms ``OverridesLike`` names."""
        if overrides is None:
            return cls()
        if isinstance(overrides, Overrides):
            return overrides
        pairs = overrides.items() if isinstance(overrides, Mapping) else overrides
        return cls(Override.at(path, value) for path, value in pairs)

    def __add__(self, other: Overrides) -> Overrides:
        return Overrides([*self.items, *other.items])

    def __iter__(self) -> Iterator[Override]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def apply(
        self,
        data: dict[str, Any],
        claims: Mapping[str, str] | None = None,
        replaced: list[OverrideReplacedWarning] | None = None,
        *,
        notice_from: int = 0,
        setters: Setters | None = None,
    ) -> dict[str, Any]:
        """A copy of ``data`` with every override applied. ``claims`` maps the fields the caller
        set itself (the one-backend form's ``tasks``, …) to what set them. An override that sets
        a field an earlier override or claim set, or a field above it, replaces that value; each
        such override from ``notice_from`` on is reported in ``replaced``, so none goes unsaid.
        ``setters`` learns which override or claim set each field, in the end."""
        out: dict[str, Any] = _unshared(data)
        claimed = dict(claims or {})
        for n, item in enumerate(self.items):
            path = item.apply(out)
            shown = item.reported()
            earlier = next((label for field, label in reversed(claimed.items()) if _covers(path, field)), None)
            if earlier is not None and replaced is not None and n >= notice_from:
                replaced.append(
                    OverrideReplacedWarning(f"{shown} replaces {earlier}: both set {path}; the later one wins.")
                )
            # What this sets replaces the claims below it, so a later override of one of those
            # fields refines the new value instead of replacing the old one; and it is the newest.
            for field in [field for field in claimed if _covers(path, field)]:
                del claimed[field]
            claimed[path] = shown
        if setters is not None:
            setters.fields = claimed
        return out

    def quote_hint(self, errors: Iterable[FieldError]) -> str:
        """How to quote each ``-O`` value that YAML read as a number, a boolean or nothing where
        a string was due, for a :py:class:`ConfigError`'s ``errors``: an error is matched to the
        ``-O`` that set its field (``FieldError.set_by``), so an error no ``-O`` caused gets none.
        The empty string when there is none. Overrides from Python get none: their values are not
        YAML. The command line adds this to the errors it shows."""
        typed = {item.reported(): item for item in self.items if item.text is not None}
        hints = []
        for error in errors:
            item = typed.get(error.set_by) if error.set_by is not None else None
            if item is None or "string_type" not in error.types:
                continue
            if not isinstance(item.value, bool | int | float | None):
                continue
            if item.reported() != item.label:  # a secret: the hint shows neither its value nor what YAML made of it
                hints.append(
                    f"{item.reported()} is not a string: -O values are YAML, so quote one that must stay a "
                    f"string: -O '{item.quoted('<value>')}'"
                )
                continue
            kind = "nothing" if item.value is None else f"the {type(item.value).__name__} {_flow(item.value)}"
            hints.append(
                f"{item.label} gave {kind}, not a string: -O values are YAML, so quote one that "
                f"must stay a string: -O '{item.quoted()}'"
            )
        return "".join(f"\n{hint}" for hint in dict.fromkeys(hints))


class Setters:
    """Who set each field of a request, besides its config: the override, or the flag of the
    one-backend form (``--tasks``), that set it last, by the field it set (a selector resolved to
    its index: ``workloads[0].tasks``), as it is shown (``Override.reported``)."""

    def __init__(self, fields: Mapping[str, str] | None = None) -> None:
        self.fields = dict(fields or {})

    def of(self, path: str) -> str | None:
        """What set ``path``, the field itself or one above it (``-O 'workloads.0.args={...}'``
        sets ``workloads[0].args.model``); None when the config did."""
        return next((label for field, label in reversed(self.fields.items()) if _covers(field, path)), None)


@dataclass(frozen=True)
class Change:
    """One field an override changed: ``path`` in the config, its value in the input config
    (``None`` when absent), the value the run used, and who changed it (``cli`` for the
    command line, ``api`` for Python code). Secrets are not recorded."""

    path: str
    before: Any
    after: Any
    source: Source = "cli"

    def record(self) -> dict[str, Any]:
        return {"path": self.path, "from": self.before, "to": self.after, "source": self.source}

    def __str__(self) -> str:
        before = "(unset)" if self.before is None else _flow(self.before)
        return f"{self.path}: {before} → {_flow(self.after)}"

    @classmethod
    def between(cls, before: Any, after: Any, source: Source = "cli", where: tuple[str, ...] = ()) -> list[Change]:
        """Every leaf that differs. Mappings are compared key by key, and lists of mappings
        (``workloads``) item by item when their length is unchanged; anything else whole."""
        if isinstance(before, dict) and isinstance(after, dict):
            keys = [*before, *(k for k in after if k not in before)]
            return [c for k in keys for c in cls.between(before.get(k), after.get(k), source, (*where, str(k)))]
        same_shape = isinstance(before, list) and isinstance(after, list) and len(before) == len(after)
        if same_shape and any(isinstance(item, dict) for item in [*before, *after]):
            return [
                c
                for i, (b, a) in enumerate(zip(before, after, strict=True))
                for c in cls.between(b, a, source, (*where, f"[{i}]"))
            ]
        if _same(before, after):
            return []
        return [cls(_render(where), Secrets.masked(before, where), Secrets.masked(after, where), source)]

    def same_edit(self, other: Change) -> bool:
        """The same field changed the same way, whoever changed it."""
        return (self.path, self.before, self.after) == (other.path, other.before, other.after)


def _same(a: Any, b: Any) -> bool:
    """Equal in type as well as value: ``1`` and ``1.0``, or ``0`` and ``false``, differ in the
    config (and on the command line built from it), though Python finds them equal."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _unshared(value: Any) -> Any:
    """A copy of ``value`` in which no container appears twice. YAML anchors and aliases load as
    one shared object, which ``copy.deepcopy`` keeps shared, so an override of one workload's
    aliased ``args`` would reach every workload that reuses them."""
    if isinstance(value, dict):
        return {k: _unshared(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_unshared(v) for v in value]
    return value


def _flow(value: Any) -> str:
    return yaml.safe_dump(value, default_flow_style=True, width=1 << 16).strip().removesuffix("...").strip()


def _covers(path: str, field: str) -> bool:
    """Setting ``path`` replaces ``field``: it is that field, or one above it."""
    return field == path or field.startswith((f"{path}.", f"{path}["))
