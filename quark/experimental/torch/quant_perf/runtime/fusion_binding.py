#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Bind fusion evidence to the selected interpreter and immutable dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.workspace.source_tree import iter_source_files

# Probe in the production interpreter without importing packages or initializing
# an accelerator. Python dispatch may change during ABBA; native libraries may not.
RUNTIME_PROBE = """
import importlib.metadata as metadata
import importlib.util
import json
import sys
from pathlib import Path
packages = {}
roots = set()
for distribution, module in (
    ('amd-quark', 'quark'), ('vllm', 'vllm'), ('torch', 'torch'),
    ('amd-aiter', 'aiter'), ('triton', 'triton'),
    ('transformers', 'transformers'), ('safetensors', 'safetensors'),
):
    try:
        version = metadata.version(distribution)
    except metadata.PackageNotFoundError:
        version = ''
    spec = importlib.util.find_spec(module)
    locations = list(spec.submodule_search_locations or []) if spec else []
    packages[module] = {'version': version, 'origin': spec.origin if spec else None,
                        'locations': locations}
    roots.update(locations)
print(json.dumps({'python': sys.version, 'executable': str(Path(sys.executable).resolve()),
                  'packages': packages, 'roots': sorted(roots)}))
"""


@lru_cache(maxsize=32768)
def _file_digest(filename: str, identity: tuple[int, ...]) -> str:
    """Rehash on file replacement or modification, including metadata changes."""
    with Path(filename).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dependency_sources(roots: set[Path], framework_roots: set[Path]) -> dict[str, Any]:
    sources, repositories = {}, {}
    for root in sorted(roots):
        if not root.is_dir():
            continue
        for path in iter_source_files(root):
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            sources[str(path)] = {"resolved": str(path.resolve()), "sha256": _file_digest(str(path), identity)}
        git = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        )
        if git.returncode == 0:
            repo, head = git.stdout.splitlines()
            # A vendored dependency can share the mutable framework's Git root.
            # Bind its Python bytes without binding authorized framework edits.
            if repo not in repositories and not any(root.is_relative_to(Path(repo)) for root in framework_roots):
                diff = subprocess.run(
                    ["git", "diff", "--no-ext-diff", "--no-textconv", "--binary", "HEAD", "--"],
                    cwd=repo,
                    capture_output=True,
                    check=True,
                ).stdout
                repositories[repo] = {"head": head, "diff_sha256": hashlib.sha256(diff).hexdigest()}
    return {"python_files": sources, "repositories": repositories}


def runtime_binding(spec: Any) -> dict[str, Any]:
    environment = {**os.environ, **getattr(spec, "runtime_env", {})}
    process = subprocess.run(
        [getattr(spec, "runtime_python", "") or sys.executable, "-c", RUNTIME_PROBE],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    inventory = json.loads(process.stdout)
    roots = {Path(root).resolve() for root in inventory.pop("roots")}
    for field in ("active_framework_repo", "active_kernel_repo"):
        if getattr(spec, field, ""):
            roots.add(Path(getattr(spec, field)).resolve())
    # Framework dispatch is intentionally switched during authoring and ABBA.
    # Its exact bytes/HEAD are checked by FusionStage and FusionCandidate instead.
    framework_roots = {
        Path(root).resolve()
        for root in inventory["packages"].get(getattr(spec, "framework", "vllm"), {}).get("locations", [])
    }
    if getattr(spec, "active_framework_repo", ""):
        framework_roots.add(Path(spec.active_framework_repo).resolve())
    inventory["dependency_sources"] = _dependency_sources(roots - framework_roots, framework_roots)
    libraries = {Path(inventory["executable"])}
    for root in roots:
        if root.is_dir():
            libraries.update(path for path in root.rglob("*") if ".so" in path.name and path.is_file())
    # ROCm's process runtime lies outside the Python package directories.
    for name in ("libamdhip64.so", "libhsa-runtime64.so.1", "libamd_comgr.so"):
        path = Path(environment.get("ROCM_PATH", "/opt/rocm")) / "lib" / name
        if path.is_file():
            libraries.add(path)
    native = {}
    for path in sorted(libraries):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        native[str(path)] = {"resolved": str(path.resolve()), "sha256": _file_digest(str(path), identity)}
    inventory["native_libraries"] = native
    return inventory
