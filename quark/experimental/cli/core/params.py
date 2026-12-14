#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Typed recipe parameters: the single source for flags, API kwargs, JSON Schema and docs (QUARK-681 D12).

A recipe declares a ``Params`` subclass. From it the framework derives:

* the argparse flags (``model_dir`` -> ``--model-dir``; ``bool`` -> ``--x/--no-x``;
  ``Literal`` -> ``choices``), via :py:func:`add_arguments`;
* the Python API keyword arguments (the field names);
* the JSON Schema served by ``--describe`` (``Params.model_json_schema()``);
* the docs tables.

argparse only collects strings; defaults and validation belong to the model, so the CLI
and the API cannot disagree. Families share fields through subclassing, e.g. a
``TorchLLMParams`` base that every LLM recipe extends.
"""

from __future__ import annotations

import argparse
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import pydantic
from pydantic import BaseModel, ConfigDict, Field
from pydantic.fields import FieldInfo

from quark.experimental.cli.core.errors import ValidationError

P = TypeVar("P", bound="Params")

_SCALARS = (str, int, float, Path)


class Params(BaseModel):
    """Base class for recipe parameters: subclass it, one field per option.

    Each recipe's ``Recipe.params`` is a subclass, usually of its family's (``TorchLLMParams``).
    The CLI turns the fields into flags (:py:func:`add_arguments`), the Python API takes them as
    keyword arguments, and ``--describe`` prints their JSON Schema, so the three always agree.
    Instances are immutable; unknown fields are errors; defaults are validated too, so an omitted
    flag meets the same constraints as a given one. A field's ``description`` is its help text.

    >>> from pydantic import Field
    >>> class CalibParams(Params):
    ...     model_dir: str = Field(description="checkpoint")
    ...     num_calib_data: int = Field(default=512, description="samples")
    ...     evaluate: bool = Field(default=True, description="report perplexity")
    >>> CalibParams(model_dir="m", num_calib_data="8")
    CalibParams(model_dir='m', num_calib_data=8, evaluate=True)
    >>> CalibParams(model_dir="m", samples=8)
    Traceback (most recent call last):
    ...
    pydantic_core._pydantic_core.ValidationError: 1 validation error for CalibParams
    ...
    """

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


TRANSITION_KEY = "transition"
"""JSON Schema key that marks a transition field in ``--describe``."""


def transition(*, description: str, **kwargs: Any) -> Any:
    """Declare a *transition* field: an option of a subcommand's flat command that its recipes keep
    while the family moves to recipes, so a model loses nothing when its recipe replaces the flat
    command. It is not covered by the allowlist. ``-h`` shows it as ``[transition]`` and
    ``--describe`` as ``"transition": true``; the L1 lint gives these fields their own budget.
    Once several recipes rely on one, it moves up the ``Params`` hierarchy as a regular field.

    ``kwargs`` go to ``pydantic.Field`` (``default``, ``min_length``, ...).

    >>> class Demo(Params):
    ...     spread: bool = transition(default=False, description="spread the model over all GPUs")
    >>> is_transition(Demo.model_fields["spread"])
    True
    >>> Demo.model_json_schema()["properties"]["spread"]["transition"]
    True
    """
    return Field(description=description, json_schema_extra={TRANSITION_KEY: True}, **kwargs)


def is_transition(info: FieldInfo) -> bool:
    """Whether a field was declared with :py:func:`transition`."""
    extra = info.json_schema_extra
    return isinstance(extra, dict) and extra.get(TRANSITION_KEY) is True


def flag_name(field: str) -> str:
    """The flag of a field.

    >>> flag_name("model_dir")
    '--model-dir'
    """
    return "--" + field.replace("_", "-")


def _unwrap_optional(annotation: Any) -> Any:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _strip_annotated(annotation: Any) -> Any:
    if typing.get_origin(annotation) is typing.Annotated:
        return typing.get_args(annotation)[0]
    return annotation


def _base_type(annotation: Any) -> Any:
    return _strip_annotated(_unwrap_optional(_strip_annotated(annotation)))


def _argparse_kwargs(name: str, annotation: Any) -> dict[str, Any]:
    base = _base_type(annotation)
    origin = typing.get_origin(base)
    if base is bool:
        return {"action": argparse.BooleanOptionalAction}
    if origin is Literal:
        choices = [c for c in typing.get_args(base) if c is not None]
        kinds = {type(c) for c in choices}
        if len(kinds) != 1 or not kinds <= {str, int, float}:
            raise TypeError(
                f"Params field '{name}': Literal choices must all be str, all int or all float on the CLI; "
                f"got {choices!r}"
            )
        return {"choices": choices, "type": kinds.pop()}
    if origin in (list, tuple):
        args = [a for a in typing.get_args(base) if a is not Ellipsis]
        if len({_base_type(a) for a in args}) > 1:
            raise TypeError(f"Params field '{name}': tuple items of different types are not supported on the CLI")
        item = _base_type(args[0])
        if typing.get_origin(item) is Literal:  # several choices: --algo rotation gptq
            return {"nargs": "*", "action": "extend", **_argparse_kwargs(name, item)}
        if item not in _SCALARS:
            raise TypeError(f"Params field '{name}': list items of type {item!r} are not supported on the CLI")
        # Zero items is a valid list; repeated flags add up, so an item starting with "-" can be
        # given as --flag=-item (see to_argv). Length limits belong to the Params model.
        return {"nargs": "*", "action": "extend", "type": item}
    if base in _SCALARS:
        return {"type": base}
    raise TypeError(f"Params field '{name}': type {annotation!r} is not supported on the CLI")


def add_arguments(parser: argparse.ArgumentParser, params_cls: type[Params]) -> None:
    """Add one flag per ``Params`` field. Values omitted on the command line are absent from
    the namespace (``argparse.SUPPRESS``), so the model applies its own defaults. A default
    factory is never called here: it may need the other fields' values.

    A ``bool`` becomes ``--x`` / ``--no-x``, a ``Literal`` a choice, a list a flag taking several
    values. ``RecipeCommand`` calls this for each recipe's parser.

    >>> from pydantic import Field
    >>> class P(Params):
    ...     model_dir: str = Field(description="checkpoint")
    ...     evaluate: bool = Field(default=True, description="report perplexity")
    >>> parser = argparse.ArgumentParser()
    >>> add_arguments(parser, P)
    >>> values_from_namespace(parser.parse_args(["--model-dir", "m", "--no-evaluate"]), P)
    {'model_dir': 'm', 'evaluate': False}
    """
    for name, field in params_cls.model_fields.items():
        kwargs = _argparse_kwargs(name, field.annotation)
        help_text = field.description or ""
        if is_transition(field):
            help_text = f"[transition] {help_text}"
        default = None if field.is_required() or field.default_factory is not None else field.get_default()
        if field.is_required():
            help_text = f"{help_text} (required)".strip()
        elif default is not None and not isinstance(default, bool):
            help_text = f"{help_text} (default: {default})".strip()
        # argparse %-formats help strings; the model's own description is left as written.
        help_text = help_text.replace("%", "%%")
        parser.add_argument(flag_name(name), dest=name, default=argparse.SUPPRESS, help=help_text, **kwargs)


def values_from_namespace(namespace: argparse.Namespace, params_cls: type[Params]) -> dict[str, Any]:
    """The ``Params`` values the user actually passed (framework flags are ignored)."""
    return {k: v for k, v in vars(namespace).items() if k in params_cls.model_fields}


def field_type(info: FieldInfo) -> Any:
    """A field's type with its constraints, which pydantic keeps in ``metadata`` (``PositiveInt``'s
    ``gt=0``), for validating one field's values on their own."""
    return typing.Annotated[(info.annotation, *info.metadata)] if info.metadata else info.annotation


def parse_params(params_cls: type[P], values: Mapping[str, Any]) -> P:
    """Validate ``values`` into ``params_cls``; errors name the CLI flag and the API kwarg and
    raise :py:class:`~quark.experimental.cli.core.errors.ValidationError` (exit 2).

    >>> from pydantic import Field
    >>> class P(Params):
    ...     num_calib_data: int = Field(default=512, description="samples")
    >>> parse_params(P, {"num_calib_data": "many"})
    Traceback (most recent call last):
    ...
    quark.experimental.cli.core.errors.ValidationError: Invalid arguments:
      --num-calib-data (num_calib_data): Input should be a valid integer, unable to parse string as an integer
    """
    try:
        return params_cls.model_validate(dict(values))
    except pydantic.ValidationError as e:
        raise _invalid(params_cls, [(err.get("loc") or ("",))[0] for err in e.errors()], e.errors()) from None


def parse_some_params(params_cls: type[Params], values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the fields in ``values`` one by one, by their type and constraints, without
    requiring the others; returns the validated values (``"false"`` becomes ``False``). Field
    validators run in :py:func:`parse_params` only: they may need other fields. A support column
    has none (``SupportMatrix.problems``), so a check matches what a plan validates."""
    fields = params_cls.model_fields
    validated: dict[str, Any] = {}
    names: list[str] = []
    errors: list[Mapping[str, Any]] = []
    for name, value in values.items():
        if name not in fields:
            names.append(name)
            errors.append({"msg": "Extra inputs are not permitted"})
            continue
        try:
            validated[name] = pydantic.TypeAdapter(field_type(fields[name])).validate_python(value)
        except pydantic.ValidationError as e:
            names.append(name)
            errors.append(e.errors()[0])
    if errors:
        raise _invalid(params_cls, names, errors)
    return validated


def _invalid(params_cls: type[Params], names: Sequence[Any], errors: Sequence[Mapping[str, Any]]) -> ValidationError:
    problems = []
    for name, err in zip(names, errors, strict=False):
        field = str(name)
        where = f"{flag_name(field)} ({field})" if field in params_cls.model_fields else (field or "arguments")
        problems.append({"field": field, "message": f"{where}: {err['msg']}"})
    lines = "\n  ".join(p["message"] for p in problems)
    return ValidationError(f"Invalid arguments:\n  {lines}", problems=problems)


def to_argv(params: Params, required: Iterable[str] = ()) -> list[str]:
    """Render ``params`` back to CLI flags (non-default values and required fields) that parse
    back to the same values. A field with a default factory is always given: the factory may
    return something else on replay. Raises ``ValueError`` for a value no flag can express:
    ``None`` for a field whose default is not ``None``, or as a list item. ``plan()`` uses it for
    ``Plan.argv``, the command a dry run shows.

    >>> from pydantic import Field
    >>> class P(Params):
    ...     model_dir: str = Field(description="checkpoint")
    ...     evaluate: bool = Field(default=True, description="report perplexity")
    ...     num_calib_data: int = Field(default=512, description="samples")
    >>> to_argv(P(model_dir="m", evaluate=False))
    ['--model-dir', 'm', '--no-evaluate']
    """
    argv: list[str] = []
    required = set(required)
    for name, field in type(params).model_fields.items():
        value = getattr(params, name)
        always = field.is_required() or field.default_factory is not None
        default = None if always else field.get_default()
        if name not in required and not always and value == default and value is not None:
            continue
        flag = flag_name(name)
        if value is None:
            if always or default is not None:
                raise ValueError(f"{flag} ({name}) = None cannot be given on the command line")
            continue
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + flag[2:])
        elif isinstance(value, list | tuple):
            if any(v is None for v in value):
                raise ValueError(f"{flag} ({name}): a None item cannot be given on the command line")
            items = [str(v) for v in value]
            # An item that looks like an option must be attached: --flag=-item, one per item.
            argv += [f"{flag}={item}" for item in items] if any(i.startswith("-") for i in items) else [flag, *items]
        else:
            text = str(value)
            argv += [f"{flag}={text}"] if text.startswith("-") else [flag, text]
    return argv
