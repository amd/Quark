# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The oldest glibc a machine needs to install one build of a locked uv project."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, ClassVar

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib


class GlibcFloor:
    """The oldest glibc a machine needs to install the ``extra`` build of the project locked in
    ``lock`` (a directory with its ``uv.lock``), read from the lock's wheels.

    Args:
        lock: The locked uv project's directory.
        extra: The build (an optional-dependencies group of the project, e.g. ``rocm``).
    """

    MANYLINUX: ClassVar[dict[str, tuple[int, int]]] = {
        "manylinux1": (2, 5),
        "manylinux2010": (2, 12),
        "manylinux2014": (2, 17),
    }
    """The glibc the legacy manylinux names stand for."""

    def __init__(self, lock: Path, extra: str) -> None:
        self.lock = lock
        self.extra = extra

    def floor(self) -> tuple[int, int] | None:
        """For every package the extra needs, the lowest floor among the wheels that fit the lock's
        CPython (its ``requires-python``, ``==3.N.*``) on Linux x86_64 (installing takes one of
        them), and the highest of those over the packages. None when the lock names no glibc, or no
        single Python (or cannot be read)."""
        try:
            document = tomllib.loads((self.lock / "uv.lock").read_text())
            packages = document["package"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return None
        pinned = re.fullmatch(r"==\s*3\.(\d+)(\..*)?", str(document.get("requires-python", "")).strip())
        if not pinned:
            return None
        minor = int(pinned.group(1))
        by_name: dict[str, list[dict[str, Any]]] = {}
        for package in packages:
            by_name.setdefault(package["name"], []).append(package)

        def resolve(dep: dict[str, Any]) -> dict[str, Any] | None:
            candidates = by_name.get(dep["name"], [])
            if "version" in dep:
                candidates = [c for c in candidates if c.get("version") == dep["version"]]
            return candidates[0] if candidates else None

        roots = [p for p in packages if p.get("source", {}).get("virtual") == "."]
        todo = [resolve(d) for root in roots for d in root.get("optional-dependencies", {}).get(self.extra, [])]
        seen: set[int] = set()
        floor: tuple[int, int] | None = None
        while todo:
            package = todo.pop()
            if package is None or id(package) in seen:
                continue
            seen.add(id(package))
            todo.extend(resolve(d) for d in package.get("dependencies", []) if self._applies(d.get("marker")))
            floors = [self._wheel_floor(w["url"].rsplit("/", 1)[-1], minor) for w in package.get("wheels", [])]
            usable = [f for f in floors if f is not None]
            if usable and any(usable):
                low = min(usable)
                floor = max(floor, low) if floor else low
        return floor if floor and floor > (0, 0) else None

    def _applies(self, marker: str | None) -> bool:
        """Whether a locked dependency edge is part of this extra's build. The lock tells the
        extras of a conflicting pair apart by a marker (``extra == 'extra-19-<project>-rocm'``); an
        edge with no such marker belongs to every build."""
        named = re.findall(r"extra == 'extra-\d+-.+?-([a-z0-9_]+)'", marker or "")
        return not named or self.extra in named

    @classmethod
    def _wheel_floor(cls, filename: str, minor: int) -> tuple[int, int] | None:
        """The oldest glibc the wheel ``filename`` runs on, for CPython 3.``minor`` on Linux x86_64:
        (0, 0) when it needs none (pure Python, or a plain ``linux_x86_64``), None when it is not for
        this platform. A compound platform tag (``manylinux_2_17_x86_64.manylinux2014_x86_64``) is an
        ``or``: the lowest floor of its parts."""
        parts = filename.removesuffix(".whl").split("-")
        if len(parts) < 5:
            return None
        py_tags, abi_tags, plat_tags = parts[-3].split("."), parts[-2].split("."), parts[-1].split(".")
        if not any(cls._python_tag_fits(tag, abi_tags, minor) for tag in py_tags):
            return None
        floors = []
        for tag in plat_tags:
            if tag == "any" or tag == "linux_x86_64":
                floors.append((0, 0))
            elif tag.endswith("_x86_64") and tag.startswith("manylinux"):
                base = tag.removesuffix("_x86_64")
                found = re.fullmatch(r"manylinux_(\d+)_(\d+)", base)
                if found:
                    floors.append((int(found.group(1)), int(found.group(2))))
                elif base in cls.MANYLINUX:
                    floors.append(cls.MANYLINUX[base])
        return min(floors) if floors else None

    @staticmethod
    def _python_tag_fits(tag: str, abi_tags: list[str], minor_wanted: int) -> bool:
        """Whether a wheel's python tag runs on CPython 3.``minor_wanted`` (``cp312``, ``cp38`` with
        ``abi3``, ``py3``)."""
        found = re.fullmatch(r"(cp|py)(\d)(\d*)", tag)
        if not found:
            return False
        kind, major, minor = found.group(1), int(found.group(2)), found.group(3)
        if major != 3:
            return False
        if not minor:
            return True
        if int(minor) == minor_wanted:
            return True
        return kind == "cp" and "abi3" in abi_tags and int(minor) < minor_wanted
