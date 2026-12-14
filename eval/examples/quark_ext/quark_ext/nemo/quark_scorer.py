# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A custom NeMo scorer, registered out-of-band through quark_ext.

Relies on the NeMo entry-point plugin system (fork PR #1): declared under the
``nemo_evaluator.scorers`` group in ``pyproject.toml``, so once the bundle is installed
``get_scorer("quark_contains")`` resolves it via NeMo's lazy plugin scan — no core edit,
no fork. This is the quark-eval side of validating that upstream contribution end to end.
"""

from __future__ import annotations

from nemo_evaluator.scoring import register_scorer
from nemo_evaluator.scoring.types import ScorerInput


@register_scorer("quark_contains")
def quark_contains(sample: ScorerInput) -> dict:
    """Toy scorer: correct when the (stripped) target appears in the response."""
    target = str(sample.target).strip()
    return {"correct": bool(target) and target in sample.response}
