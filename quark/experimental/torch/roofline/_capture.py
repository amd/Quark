#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Bind structural evidence to one complete capture, including file contents."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seal_capture(directory: Path, rank: int, capture_id: str, *, complete: bool) -> None:
    names = [f"rank{rank}.{suffix}.json" for suffix in ("trace", "annotations", "mapping")]
    manifest = {
        "capture_id": capture_id,
        "complete": complete,
        "files": {name: file_digest(directory / name) for name in names} if complete else {},
    }
    (directory / f"rank{rank}.capture.json").write_text(json.dumps(manifest, indent=2) + "\n")


def validate_capture(directory: Path, rank: int, capture_id: str) -> None:
    path = directory / f"rank{rank}.capture.json"
    if not path.is_file():
        raise ValueError(f"Missing capture manifest: {path}")
    manifest = json.loads(path.read_text())
    if not manifest.get("complete") or manifest.get("capture_id") != capture_id:
        raise ValueError(f"Incomplete or mismatched capture identity: {path}")
    names = {f"rank{rank}.{suffix}.json" for suffix in ("trace", "annotations", "mapping")}
    if set(manifest.get("files", {})) != names:
        raise ValueError(f"Incomplete capture file set: {path}")
    for name, digest in manifest["files"].items():
        if not (directory / name).is_file() or file_digest(directory / name) != digest:
            raise ValueError(f"Capture file was replaced or modified: {directory / name}")
