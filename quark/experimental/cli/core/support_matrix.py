#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The allowlist of tested combinations for one recipe (QUARK-681 D3).

Unsupported by default: a request is allowed only if it equals one row on every column.
:py:meth:`SupportMatrix.check` is pure and returns a :py:class:`CheckResult`; the CLI turns a
failed check into exit 3 and the API into :py:class:`UnsupportedError`. The same rows drive
``--list-supported``, the L2 test matrix and the user guide's tables (:py:meth:`SupportMatrix.to_rst`).

Build matrices compactly, with :py:meth:`SupportMatrix.product` for each block of combinations
and ``|`` to join blocks:

>>> matrix = SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None, "fp8"]) | (
...     SupportMatrix.product(quant_scheme=["int4_wo_128"], algo=["awq", "gptq"], kv_cache_dtype=[None])
... )
>>> len(matrix)
4
>>> matrix.check({"quant_scheme": "fp8", "algo": None, "kv_cache_dtype": "fp8"}).ok
True
>>> result = matrix.check({"quant_scheme": "int4_wo_128", "algo": "smoothquant", "kv_cache_dtype": None})
>>> result.ok, [row["algo"] for row in result.near_matches[:2]]
(False, ['awq', 'gptq'])
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from quark.experimental.cli.core.errors import UnsupportedError
from quark.experimental.cli.core.params import field_type

Row = dict[str, Any]
_MISSING = object()


def _fmt(row: Mapping[str, Any]) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in row.items())


@dataclass(frozen=True)
class CheckResult:
    """Outcome of :py:meth:`SupportMatrix.check`, also returned by ``api.check()`` and printed by
    ``--check``. Never raises by itself; :py:meth:`raise_if_unsupported` turns it into exit 3."""

    ok: bool
    """Whether the requested combination is one of the rows."""
    requested: Row
    """The request's values for the matrix columns."""
    near_matches: tuple[Row, ...] = field(default=())
    """Up to three supported rows differing from the request in the fewest columns, closest first;
    empty when ``ok``."""

    def message(self) -> str:
        """The one-paragraph answer ``--check`` prints."""
        if self.ok:
            return f"Supported: {_fmt(self.requested)}"
        hint = "\n".join(f"  - {_fmt(row)}" for row in self.near_matches)
        return (
            f"Requested combination is not supported: {_fmt(self.requested)}\n"
            f"Closest supported combinations:\n{hint}\n"
            "Use --list-supported to see all supported combinations."
        )

    def raise_if_unsupported(self) -> None:
        """Raise :py:class:`~quark.experimental.cli.core.errors.UnsupportedError` (exit 3), with the near
        matches, unless ``ok``."""
        if not self.ok:
            raise UnsupportedError(self.message(), near_matches=[dict(r) for r in self.near_matches])

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form, the ``data`` of ``--check --format json``."""
        return {"ok": self.ok, "requested": self.requested, "near_matches": list(self.near_matches)}


class SupportMatrix:
    """Immutable set of supported rows (``Recipe.support``); every row has the same columns, each a
    field of the recipe's ``Params``. Build it with :py:meth:`product`, ``|`` and :py:meth:`exclude`
    (see the module's example)."""

    def __init__(self, rows: Iterable[Mapping[str, Any]]) -> None:
        # Deep copies in and out: a caller can never change the allowlist through a shared cell.
        self._rows: tuple[Row, ...] = tuple(copy.deepcopy(dict(row)) for row in rows)
        self._keys: tuple[str, ...] = tuple(self._rows[0]) if self._rows else ()
        for row in self._rows:
            if set(row) != set(self._keys):
                raise ValueError(f"SupportMatrix rows must share the columns {self._keys}; got {tuple(row)}")

    @classmethod
    def product(cls, **axes: Iterable[Any]) -> SupportMatrix:
        """All combinations of the given column values."""
        names = list(axes)
        return cls(
            dict(zip(names, values, strict=True)) for values in itertools.product(*(list(v) for v in axes.values()))
        )

    def __or__(self, other: SupportMatrix) -> SupportMatrix:
        rows = list(self._rows) + [r for r in other._rows if r not in self._rows]
        return SupportMatrix(rows)

    def exclude(self, **cell: Any) -> SupportMatrix:
        """Drop the rows that match every given column value. Unknown columns are an error, so a
        mistyped name cannot silently keep (or drop) every row."""
        if self._rows and (unknown := sorted(set(cell) - set(self._keys))):
            raise ValueError(f"SupportMatrix.exclude: unknown columns {unknown}; the columns are {self._keys}")
        return SupportMatrix(r for r in self._rows if not all(r[k] == v for k, v in cell.items()))

    @property
    def keys(self) -> tuple[str, ...]:
        """The column names, in the order of the first row."""
        return self._keys

    @property
    def rows(self) -> list[Row]:
        """A copy of the rows, as ``--list-supported`` prints them."""
        return [copy.deepcopy(r) for r in self._rows]

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self._rows)

    def check(self, values: Mapping[str, Any] | BaseModel) -> CheckResult:
        """Is the projection of ``values`` onto the matrix columns one of the rows? A column the
        request does not give is a mismatch, never an implicit ``None``."""
        if isinstance(values, BaseModel):
            given = {k: getattr(values, k) for k in self._keys if hasattr(values, k)}
        else:
            given = {k: values[k] for k in self._keys if k in values}
        requested = copy.deepcopy(given)
        if len(requested) == len(self._keys) and requested in self._rows:
            return CheckResult(ok=True, requested=requested)
        ranked = sorted(self._rows, key=lambda r: sum(r[k] != requested.get(k, _MISSING) for k in self._keys))
        return CheckResult(ok=False, requested=requested, near_matches=tuple(copy.deepcopy(r) for r in ranked[:3]))

    def problems(self, params_cls: type[BaseModel]) -> list[str]:
        """Columns that are not ``Params`` fields, columns with a field validator, values a field
        would reject, and values it would change (``"1"`` for an ``int`` field), which no request
        could ever match (L1 lint)."""
        found: list[str] = []
        fields = params_cls.model_fields
        validated = {
            name
            for decorator in params_cls.__pydantic_decorators__.field_validators.values()
            for name in (fields if "*" in decorator.info.fields else decorator.info.fields)
        }
        for key in self._keys:
            if key not in fields:
                found.append(f"column '{key}' is not a field of {params_cls.__name__}")
                continue
            if key in validated:
                # check() and the matrix could not tell which value a validator turns a request into.
                found.append(f"column '{key}' has a field validator; constrain a support column by its type only")
                continue
            adapter: TypeAdapter[Any] = TypeAdapter(field_type(fields[key]))
            for value in {repr(r[key]): r[key] for r in self._rows}.values():
                try:
                    accepted = adapter.validate_python(value)
                except PydanticValidationError:
                    found.append(f"column '{key}': value {value!r} is not accepted by the field type")
                    continue
                if accepted != value or type(accepted) is not type(value):
                    found.append(f"column '{key}': value {value!r} becomes {accepted!r}; write {accepted!r}")
        return found

    def to_markdown(self) -> str:
        if not self._rows:
            return "_No supported combinations declared._"
        lines = ["| " + " | ".join(self._keys) + " |", "| " + " | ".join("---" for _ in self._keys) + " |"]
        lines += ["| " + " | ".join(str(r[k]) for k in self._keys) + " |" for r in self._rows]
        return "\n".join(lines)

    def blocks(self) -> list[dict[str, list[Any]]]:
        """The rows as few blocks as this greedy merge finds: each block is a product of its columns'
        values, and together they are exactly the rows. Two blocks that differ in one column only
        become one. The docs print one line per block.

        >>> matrix = SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None, "fp8"]) | (
        ...     SupportMatrix.product(quant_scheme=["int8", "int4_wo_128"], algo=[None], kv_cache_dtype=[None])
        ... )
        >>> for block in matrix.blocks():
        ...     print(block)
        {'quant_scheme': ['fp8'], 'algo': [None], 'kv_cache_dtype': [None, 'fp8']}
        {'quant_scheme': ['int8', 'int4_wo_128'], 'algo': [None], 'kv_cache_dtype': [None]}
        """

        def same(a: list[Any], b: list[Any]) -> bool:
            return len(a) == len(b) and all(v in b for v in a)

        blocks = [{k: [row[k]] for k in self._keys} for row in self._rows]
        merged = True
        while merged:
            merged = False
            for i, j in itertools.combinations(range(len(blocks)), 2):
                differ = [k for k in self._keys if not same(blocks[i][k], blocks[j][k])]
                if len(differ) == 1:  # one column apart: their union is still a product
                    blocks[i][differ[0]] += [v for v in blocks[j][differ[0]] if v not in blocks[i][differ[0]]]
                    del blocks[j]
                    merged = True
                    break
        return copy.deepcopy(blocks)

    def to_rst(self) -> str:
        """reStructuredText table of the :py:meth:`blocks`, headed by the columns' flags, as the user
        guide shows a recipe's allowlist (the ``quark-cli-support`` directive of the docs).

        >>> print(SupportMatrix.product(quant_scheme=["fp8"], algo=[None, "awq"]).to_rst())
        .. list-table::
           :header-rows: 1
        <BLANKLINE>
           * - ``--quant-scheme``
             - ``--algo``
           * - ``fp8``
             - none or ``awq``
        """
        if not self._rows:
            return "*No supported combinations declared.*"

        def cell(values: list[Any]) -> str:
            # A list is a flag's several values: ``rotation gptq`` is --algo rotation gptq.
            shown = [
                "none" if v is None else f"``{' '.join(map(str, v)) if isinstance(v, list) else v}``" for v in values
            ]
            return ", ".join(shown[:-1]) + " or " + shown[-1] if len(shown) > 1 else shown[0]

        out = [".. list-table::", "   :header-rows: 1", ""]
        for values in [[f"``--{k.replace('_', '-')}``" for k in self._keys]] + [
            [cell(block[k]) for k in self._keys] for block in self.blocks()
        ]:
            out += [f"   {'*' if i == 0 else ' '} - {v}" for i, v in enumerate(values)]
        return "\n".join(out)
