# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compare a backend's ``args`` with the pinned evaluator's own command line and config models.

A backend's schemas (``NativeSchema``) declare in ``upstream`` where their names come from in
the evaluator: an argparse or click/typer command, a pydantic config model, or names the
evaluator's source reads (a file, an environment variable). ``UpstreamCheck`` reads each of them
with the backend's own interpreter, in its managed venv, and lists every difference: a field the
evaluator does not have, an evaluator option ``args`` neither take nor refuse, and short forms or
abbreviations that differ from the main command's.

A backend's args record in ``checked_against`` the evaluator pin they were last checked against,
so a lock bump fails CI until they are checked again: ``python -m quark_eval.upstream --record``
checks every stale backend and, when nothing differs, writes the new pin.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, TypeAlias, Union, get_args, get_origin

from .backend import BackendArgs, NativeSchema
from .envs import LockedPackage, backend_environ

if TYPE_CHECKING:
    from .backend import BackendAdapter

SchemaClass: TypeAlias = type[NativeSchema]
"""A ``NativeSchema`` subclass: a backend's args, or a section of them."""


@dataclass(frozen=True)
class UpstreamOptions:
    """The names one part of the evaluator accepts: each long option (without ``--``), field or
    positional, mapped to its short forms (without ``-``), and whether a prefix of a long option
    is accepted."""

    names: dict[str, tuple[str, ...]]
    abbreviations: bool = False


class Upstream(ABC):
    """Where one part of a backend's ``args`` comes from in the pinned evaluator."""

    main: bool = False
    """The backend's main command (the one ``extra_args`` go to), whose short forms and
    abbreviations ``BackendArgs.short_options`` / ``abbreviations`` copy."""

    @property
    @abstractmethod
    def label(self) -> str:
        """How messages name it: ``lm_eval run``, ``EvalConfig``, ..."""

    @abstractmethod
    def query(self) -> dict[str, Any]:
        """What ``quark_eval.upstream_probe`` reads for this part with the backend's interpreter:
        the probe's ``kind`` and its arguments."""

    def read(self, python: Path) -> UpstreamOptions:
        data = _probe(python, self.query(), self.label)
        return UpstreamOptions({k: tuple(v) for k, v in data["names"].items()}, data["abbreviations"])


# Run as a file, by path: the backend's venv does not have quark-eval.
_PROBE = Path(__file__).with_name("upstream_probe.py")
_MODULE = f"{__package__}.upstream"  # quark_eval.upstream, or quark.experimental.eval.upstream when mounted


def _probe(python: Path, query: dict[str, Any], label: str) -> dict[str, Any]:
    """What ``upstream_probe.py`` prints for ``query``, run with ``python``."""
    argv = [str(python), "-I", str(_PROBE), json.dumps(query)]
    proc = subprocess.run(argv, capture_output=True, encoding="utf-8", errors="replace", env=backend_environ())
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-15:])
        raise RuntimeError(f"reading {label} with {python} failed:\n{tail}")
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def installed_pin(python: Path, package: str) -> str | None:
    """``package`` as installed for ``python``, spelled like ``LockedPackage.pin``; None when it
    cannot be read there (not installed, or no such interpreter)."""
    try:
        return str(_probe(python, {"kind": "installed", "package": package}, package)["pin"])
    except (RuntimeError, OSError):
        return None


def checked_pins(pins: Sequence[tuple[str, str]]) -> str:
    """How ``checked_against`` spells a backend's evaluator pins, ``(package, pin)`` in
    ``BackendInfo.packages`` order: one package's pin alone (``5.0.2``, ``2.0.dev0 @ d6de81643928``);
    several, each after its package's name, joined by `` + `` (``swebench 5.0.2 + mini-swe-agent 2.4.6``)."""
    if len(pins) == 1:
        return pins[0][1]
    return " + ".join(f"{package} {pin}" for package, pin in pins)


def _named(packages: Sequence[str], pins: str) -> str:
    """``pins`` (as ``checked_pins`` spells them) as a message shows them: with the package's name
    when there is one package, as they are when each already names its own."""
    return f"{packages[0]} {pins}" if len(packages) == 1 else pins


def unchecked(adapter: BackendAdapter, python: Path) -> str | None:
    """Why ``adapter``'s args may not match the evaluators installed for ``python``, an
    interpreter other than its managed venv: they are not the pins they were checked against.
    None when they are, or when the args record no pin."""
    root, packages = adapter.args_model, adapter.info.packages
    if not root.checked_against or not packages:
        return None
    installed = {package: installed_pin(python, package) for package in packages}
    missing = [package for package, pin in installed.items() if pin is None]
    if not missing and checked_pins([(p, pin) for p, pin in installed.items() if pin]) == root.checked_against:
        return None
    if missing:
        found = f"has no {' or '.join(missing)} that quark-eval can read"
    else:
        found = f"has {_named(packages, checked_pins([(p, pin) for p, pin in installed.items() if pin]))}"
    return (
        f"backend '{adapter.name}': its args were checked against {_named(packages, root.checked_against)}, but "
        f"{python} {found}; an option they take or refuse may be missing or named differently there."
    )


@dataclass(frozen=True)
class ArgparseCommand(Upstream):
    """An argparse command: ``parser`` is evaluated in ``module`` (``"HarnessCLI()._parser"``),
    then ``command`` walks its sub-commands (``("run",)``). ``prog`` names it in messages
    (default: the top-level package)."""

    module: str
    parser: str
    command: tuple[str, ...] = ()
    main: bool = True
    prog: str = ""

    @property
    def label(self) -> str:
        return " ".join([self.prog or self.module.split(".")[0], *self.command])

    def query(self) -> dict[str, Any]:
        return {"kind": "argparse", "module": self.module, "parser": self.parser, "command": list(self.command)}


@dataclass(frozen=True)
class ClickCommand(Upstream):
    """A click command, or a typer app: ``app`` in ``module``, then ``command`` walks its
    sub-commands. ``prog`` names it in messages (default: the top-level package)."""

    module: str
    app: str
    command: tuple[str, ...] = ()
    main: bool = True
    prog: str = ""

    @property
    def label(self) -> str:
        return " ".join([self.prog or self.module.split(".")[0], *self.command])

    def query(self) -> dict[str, Any]:
        return {"kind": "click", "module": self.module, "app": self.app, "command": list(self.command)}


@dataclass(frozen=True)
class PydanticModel(Upstream):
    """A pydantic config model of the evaluator: its field names (aliases where set)."""

    module: str
    model: str

    @property
    def label(self) -> str:
        return self.model

    def query(self) -> dict[str, Any]:
        return {"kind": "pydantic", "module": self.module, "model": self.model}


@dataclass(frozen=True)
class SourceLiterals(Upstream):
    """Inputs that are not options, such as a file or an environment variable the evaluator
    reads: a field is upstream when the package's Python source has its string literal."""

    package: str
    names: dict[str, str] = field(default_factory=dict)
    """Field name → the literal the source reads it by (``"test_case_ids_to_generate.json"``)."""

    @property
    def label(self) -> str:
        return f"{self.package}'s source"

    def query(self) -> dict[str, Any]:
        return {"kind": "source", "package": self.package, "names": self.names}


def compare(schema: SchemaClass, parts: list[tuple[Upstream, UpstreamOptions]]) -> list[str]:
    """Every difference between ``schema`` and what its upstream ``parts`` accept."""
    ours = set(schema.native_names())
    upstream = {name for _, options in parts for name in options.names}
    labels = ", ".join(source.label for source, _ in parts)
    problems = [f"{schema.__name__}: {name!r} is not in {labels}" for name in sorted(ours - upstream)]
    for source, options in parts:
        for name in sorted(set(options.names) - ours - set(schema.refused)):
            problems.append(f"{schema.__name__}: {source.label} has {name!r}, which it neither takes nor refuses")
    mains = [options for source, options in parts if source.main]
    if issubclass(schema, BackendArgs) and mains:
        shorts = {short: name for options in mains for name, forms in options.names.items() for short in forms}
        for short in sorted(set(shorts) | set(schema.short_options)):
            if shorts.get(short) != schema.short_options.get(short):
                problems.append(
                    f"{schema.__name__}: -{short} is {shorts.get(short) or 'no option'} in the main command, "
                    f"{schema.short_options.get(short) or 'missing'} in short_options"
                )
        abbreviations = any(options.abbreviations for options in mains)
        if abbreviations != schema.abbreviations:
            problems.append(
                f"{schema.__name__}: abbreviations is {schema.abbreviations}, the main command's {abbreviations}"
            )
    return problems


def schemas(schema: SchemaClass) -> Iterator[SchemaClass]:
    """``schema`` and every ``NativeSchema`` nested in its fields or listed in its ``sections``,
    each once."""
    seen: list[SchemaClass] = []

    def visit(annotation: object) -> None:
        if isinstance(annotation, type) and issubclass(annotation, NativeSchema):
            if annotation not in seen:
                seen.append(annotation)
                for info in annotation.model_fields.values():
                    visit(info.annotation)
                for section in annotation.sections:
                    visit(section)
        elif get_origin(annotation) in (Annotated, Union, UnionType, list, dict, tuple):
            for arg in get_args(annotation):
                visit(arg)

    visit(schema)
    yield from seen


class UpstreamCheck:
    """Compares a backend's ``args`` schemas with the pinned evaluator, read with the backend's
    own interpreter (building its managed venv if needed)."""

    def __init__(self, adapter: BackendAdapter) -> None:
        self.adapter = adapter

    def problems(self) -> list[str]:
        root = self.adapter.args_model
        if not root.model_fields and not root.upstream:
            return []
        if not root.upstream:
            return [f"{self.adapter.name}: {root.__name__} declares no upstream"]
        python = self.adapter.native_env().ensure()
        found: list[str] = []
        for schema in schemas(root):
            if schema.upstream:
                parts = [(source, source.read(python)) for source in schema.upstream]
                found += [f"{self.adapter.name}: {problem}" for problem in compare(schema, parts)]
        return found

    def pinned(self) -> str | None:
        """The evaluators' pins in the backend's ``uv.lock``, as ``checked_against`` spells them
        (``checked_pins``); None when it has no ``info.packages``, or the lock misses one."""
        lock, packages = self.adapter.lock, self.adapter.info.packages
        if lock is None or not packages:
            return None
        locked = [LockedPackage.find(lock, package) for package in packages]
        if any(found is None for found in locked):
            return None
        return checked_pins([(found.name, found.pin) for found in locked if found is not None])

    def unlocked(self) -> list[str]:
        """The evaluators the backend declares (``info.packages``) that its ``uv.lock`` does not pin;
        empty when it pins them all, or the backend has no lock."""
        lock = self.adapter.lock
        if lock is None:
            return []
        return [package for package in self.adapter.info.packages if LockedPackage.find(lock, package) is None]

    def stale(self) -> str | None:
        """Why the args must be checked again: the lock pins another evaluator than their
        ``checked_against`` records, or does not pin one the backend declares. None when it pins
        exactly what they record, or there is nothing to check."""
        root = self.adapter.args_model
        if not root.upstream:
            return None
        unlocked = self.unlocked()
        if unlocked:
            return (
                f"{self.adapter.name}: info.packages declares {', '.join(unlocked)}, but its uv.lock does not "
                "pin it; lock every package the backend runs, or drop it from info.packages"
            )
        pinned = self.pinned()
        if pinned is None or pinned == root.checked_against:
            return None
        return (
            f"{self.adapter.name}: {root.__name__}.checked_against is {root.checked_against!r}, but the lock pins "
            f"{_named(self.adapter.info.packages, pinned)}; run `python -m {_MODULE} --record "
            f"{self.adapter.name}`"
        )

    def record(self) -> bool:
        """When the args are stale, check them against the newly pinned evaluator and, if nothing
        differs, write its pin into ``checked_against`` in the args' source file. Whether it wrote;
        ``ValueError`` listing the differences when there are any, or when the lock misses one of
        the backend's evaluators, so there is no pin to record."""
        stale = self.stale()
        if stale is None:
            return False
        pinned = self.pinned()
        if pinned is None:
            raise ValueError(stale)
        problems = self.problems()
        if problems:
            raise ValueError("\n".join(problems))
        _write_checked_against(self.adapter.args_model, pinned)
        return True


def _write_checked_against(schema: type[BackendArgs], pin: str) -> None:
    """Set ``checked_against`` in the class body of ``schema``'s source: replace its assignment,
    or add one after ``upstream``'s."""
    path = Path(inspect.getsourcefile(schema) or "")
    source = path.read_text(encoding="utf-8")
    [cls] = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef) and n.name == schema.__name__]
    assigned = {
        node.target.id: node
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None
    }
    lines = source.splitlines(keepends=True)
    if "checked_against" in assigned:
        node = assigned["checked_against"]
        start, end = node.lineno - 1, node.end_lineno or node.lineno
    elif "upstream" in assigned:
        node = assigned["upstream"]
        start = end = node.end_lineno or node.lineno
    else:
        raise ValueError(f"{path}: {schema.__name__} assigns no upstream to put checked_against after")
    indent = " " * node.col_offset
    lines[start:end] = [f"{indent}checked_against: ClassVar[str] = {json.dumps(pin)}\n"]
    path.write_text("".join(lines))


def main(argv: list[str] | None = None) -> int:
    """``python -m quark_eval.upstream [--record] [backend ...]``: check each backend's args
    against its pinned evaluator, or with ``--record``, record the pin of every stale backend
    whose check passes."""
    from .registry import BackendRegistry

    parser = argparse.ArgumentParser(prog=f"python -m {_MODULE}", description=main.__doc__)
    parser.add_argument("backends", nargs="*", help="default: every installed backend whose args declare an upstream")
    parser.add_argument("--record", action="store_true", help="write the new pin into checked_against when it passes")
    args = parser.parse_args(argv)
    registry = BackendRegistry()
    names = args.backends or [n for n in registry.available() if registry.resolve(n).args_model.upstream]
    failed = False
    for name in names:
        check = UpstreamCheck(registry.resolve(name))
        if args.record:
            try:
                if check.record():
                    print(f"{name}: checked against {check.pinned()}; recorded it")
            except ValueError as exc:
                print(exc)
                failed = True
            continue
        stale = check.stale()
        for problem in check.problems() + ([stale] if stale else []):
            print(problem)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    # Through the package's module, not this __main__ copy, so its classes are the backends' own.
    from .upstream import main as _main

    raise SystemExit(_main())
