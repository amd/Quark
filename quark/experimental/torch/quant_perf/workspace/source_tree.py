#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared classification rules for managed source trees."""

from __future__ import annotations

import os
from collections.abc import Callable, Collection, Iterator
from pathlib import Path

COMPILED_SOURCE_SUFFIXES = frozenset({".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hip", ".hpp"})

_GENERATED_DIRECTORY_NAMES = frozenset(
    {
        ".cache",
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".triton",
        ".torchinductor",
        "CMakeFiles",
        "__pycache__",
        "_skbuild",
        "build",
        "torch_compile_debug",
    }
)

_GENERATED_FILE_SUFFIXES = frozenset(
    {
        ".d",
        ".log",
        ".ninja",
        ".o",
        ".obj",
        ".pyc",
        ".pyo",
        ".tmp",
    }
)

_COMPILED_ASSET_SUFFIXES = frozenset(
    {
        ".a",
        ".co",
        ".hsaco",
        ".so",
    }
)


def is_framework_build_input(path: str | Path) -> bool:
    """Identify known native build inputs by their repository-relative path."""
    candidate = Path(path)
    return (
        candidate.suffix in COMPILED_SOURCE_SUFFIXES
        or (bool(candidate.parts) and candidate.parts[0] in {"csrc", "cmake", "rust"})
        or candidate.name in {"CMakeLists.txt", "setup.py", "pyproject.toml", "rust-toolchain.toml"}
        or (candidate.parts[:1] == ("tools",) and candidate.name.startswith("build") and candidate.suffix == ".py")
        or candidate == Path("vllm/envs.py")
    )


def source_search_excluded_directory_names() -> tuple[str, ...]:
    return tuple(sorted(_GENERATED_DIRECTORY_NAMES))


def is_generated_workspace_path(path: str | Path) -> bool:
    candidate = Path(path)
    return any(part in _GENERATED_DIRECTORY_NAMES for part in candidate.parts) or (
        candidate.suffix.lower() in _GENERATED_FILE_SUFFIXES
    )


def source_tree_ignore(
    root: Path, *, retained_paths: Collection[str] = (), excluded_roots: Collection[str] = ()
) -> Callable[[str, list[str]], list[str]]:
    """Build a copy/walk filter while preserving explicitly bound source paths.

    :param root: Source tree whose relative paths are classified.
    :param retained_paths: Tracked or previously bound files, including their parents.
    :param excluded_roots: Parent-owned artifact directories at the tree root.
    :return: A callback compatible with ``shutil.copytree(ignore=...)``.
    """
    root = root.absolute()
    retained = {Path(name) for name in retained_paths}
    retained.update(parent for name in retained_paths for parent in Path(name).parents)

    def ignore(directory: str, names: list[str]) -> list[str]:
        current = Path(directory).absolute().relative_to(root)
        return [
            name
            for name in names
            if (current / name).parts[0] in excluded_roots
            or (current / name not in retained and is_generated_workspace_path(current / name))
        ]

    return ignore


def iter_source_files(
    root: Path,
    *,
    suffixes: Collection[str] = (".py",),
    retained_paths: Collection[str] = (),
    excluded_roots: Collection[str] = (),
) -> Iterator[Path]:
    """Walk source files without descending into generated cache directories.

    :param root: Source tree to inspect; directory symlinks are not followed.
    :param suffixes: Source extensions to include.
    :param retained_paths: Files that must remain visible even in excluded directories.
    :param excluded_roots: Parent-owned artifact directories at the tree root.
    :return: Source paths under the supplied root.
    """
    ignore = source_tree_ignore(root, retained_paths=retained_paths, excluded_roots=excluded_roots)
    for directory, directories, files in os.walk(root):
        excluded = set(ignore(directory, directories + files))
        directories[:] = sorted(name for name in directories if name not in excluded)
        for name in sorted(files):
            path = Path(directory) / name
            if name not in excluded and path.suffix in suffixes and path.is_file():
                yield path


def is_runtime_generated_change(path: str | Path) -> bool:
    candidate = Path(path)
    parts = candidate.parts
    return (
        is_generated_workspace_path(candidate)
        or (len(parts) == 3 and parts[:2] == ("aiter", "jit") and _has_shared_library_name(candidate.name))
        or (parts[:3] == ("aiter", "jit", "flydsl_cache") and candidate.suffix in {".pkl", ".lock"})
    )


def is_searchable_source(path: str | Path, repo: str | Path) -> bool:
    candidate = Path(path).absolute()
    root = Path(repo).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        return False
    return not is_generated_workspace_path(relative)


def _has_shared_library_name(name: str) -> bool:
    lower = name.lower()
    return lower.endswith(".so") or ".so." in lower


def is_compiled_runtime_asset(path: str | Path) -> bool:
    path = Path(path)
    if path.suffix.lower() in _COMPILED_ASSET_SUFFIXES or _has_shared_library_name(path.name):
        return True
    if path.suffix or not os.access(path, os.X_OK):
        return False
    try:
        with path.open("rb") as stream:
            return stream.read(4) == b"\x7fELF"
    except OSError:
        return False
