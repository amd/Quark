# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A custom lm-eval metric, registered out-of-band through quark_ext.

Declared in ``manifest.yaml`` and advertised via the ``lm_eval.metrics`` entry-point group
in ``pyproject.toml``, so an installed bundle auto-registers. For the in-process dev path
quark-eval passes ``--plugins quark_ext.lmeval.quark_lastword_metric`` (see the lm-eval
adapter's ``register_extensions``), which imports this module so the decorator runs.
"""

from __future__ import annotations

# Populate lm-eval's built-in metric/aggregation registries before we register: the
# register_metric decorator resolves ``aggregation`` eagerly at decoration time.
import lm_eval.api.metrics  # noqa: F401
from lm_eval.api.registry import register_metric


@register_metric(metric="quark_lastword", higher_is_better=True, aggregation="mean")
def quark_lastword(items: list) -> float:
    """Toy generate_until metric: 1.0 if the gold last word appears in the generation.

    lm-eval calls this once per doc with ``[gold, prediction]``.
    """
    gold, pred = items
    gold = str(gold).strip()
    return 1.0 if gold and gold in str(pred) else 0.0
