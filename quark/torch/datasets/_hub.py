#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Single indirection point for dataset loading.

Every module of :py:mod:`quark.torch.datasets` calls ``_hub.load_dataset(...)`` through this module attribute, so
tests (and offline harnesses) can substitute the loader in one place::

    monkeypatch.setattr(quark.torch.datasets._hub, "load_dataset", fake_load_dataset)
"""

from __future__ import annotations

import os
from typing import Any


def load_dataset(*args: Any, **kwargs: Any) -> Any:
    """Thin wrapper around ``datasets.load_dataset`` (imported lazily)."""
    from datasets import load_dataset as _load_dataset

    return _load_dataset(*args, **kwargs)


def quark_root_file(filename: str) -> str:
    """Resolve ``filename`` under ``$QUARK_ROOT``, erroring clearly if it is unset."""
    root = os.environ.get("QUARK_ROOT")
    if not root:
        raise FileNotFoundError(
            f"QUARK_ROOT is not set; cannot locate '{filename}'. Set QUARK_ROOT to the "
            "directory containing the reasoning-trace JSONL files."
        )
    return os.path.join(root, filename)
