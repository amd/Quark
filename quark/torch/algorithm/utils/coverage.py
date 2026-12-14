#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Report which modules an algorithm's configured patterns select.

Algorithms select modules by matching patterns (``inside_layer_modules`` for the Hessian family,
``scaling_layers`` for AWQ/ASQ/SmoothQuant) against the preprocessed module tree. A pattern that
matches nothing has no effect and gives no sign of it: unindexed ``mlp.experts.down_proj`` does
not match ``mlp.experts.17.down_proj`` under ``fnmatch``, so the algorithm skips those modules.

``SelectionPlan`` resolves the patterns once, and ``validate()`` warns about a pattern that
matched no modules in a group, naming the pattern and the groups. It only warns.

A config can cover layers that have different modules (dense and MoE layers, attention and
linear-attention layers), so a pattern that matches nothing in one layer is not always a mistake.
``validate()`` reports a pattern in a group when either:

- the pattern matched no module in any group, or
- it matched nothing in this group, but other patterns of the same block did.

A block is the set of patterns that share a prefix: ``mlp.experts.*.gate_proj`` and
``mlp.experts.*.down_proj`` are both in the block ``mlp.experts.*``. A dense layer has no experts, so
its unmatched expert patterns are left out of the warning. A MoE layer that has expert
``gate_proj`` modules but no ``down_proj`` is listed under ``mlp.experts.*.down_proj``.

Usage for a new algorithm::

    # preprocessing / setup: one group per unit apply() processes (e.g. one per decoder layer)
    self.selection_plan = SelectionPlan.resolve(
        algorithm=type(self).__name__,
        kind="inside_layer_modules",
        patterns=patterns_by_group,  # {group: patterns}
        module_names=module_names_by_group,  # {group: candidate module names}
    )
    self.selection_plan.validate()  # warns about patterns that matched nothing

    # apply()
    for matched_names in self.selection_plan.groups[group].values():  # one batch per pattern
        ...

Then set ``supports_selection_check = True`` on the processor class. ``apply_advanced_quant_algo``
logs a warning that no check is done for every algorithm that leaves it ``False``.

``resolve()`` matches each group's patterns against that group's module names once, up front.
``apply()`` must only read the stored ``groups``: matching again there would let what runs drift
from what ``validate()`` reported.
"""

from __future__ import annotations

import fnmatch
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

__all__ = ["SelectionPlan"]


class SelectionPlan:
    """What an algorithm will operate on, resolved once after preprocessing.

    A group is whatever unit the algorithm processes at a time (a decoder layer, a conv block, the
    whole model). The plan does not assume a model architecture, and each group has its own
    patterns.
    """

    def __init__(
        self,
        algorithm: str,
        kind: str,
        groups: Mapping[str, Mapping[str, tuple[str, ...]]],
        blocks: Mapping[str, str] | None = None,
    ) -> None:
        self.algorithm = algorithm
        self.kind = kind
        #: pattern -> block it belongs to; patterns not listed use their prefix before the last dot.
        self._blocks = dict(blocks or {})
        #: group name -> {pattern: module names it matched in that group}. Read-only, so what
        #: ``validate()`` reported is what ``apply()`` reads.
        self.groups: Mapping[str, Mapping[str, tuple[str, ...]]] = MappingProxyType(
            {
                group: MappingProxyType({pattern: tuple(matched) for pattern, matched in pattern_matches_map.items()})
                for group, pattern_matches_map in groups.items()
            }
        )

    @classmethod
    def resolve(
        cls,
        algorithm: str,
        kind: str,
        patterns: Mapping[str, Iterable[str]],
        module_names: Mapping[str, Iterable[str]],
    ) -> SelectionPlan:
        """Match each group's ``patterns`` against that group's ``module_names`` with fnmatch, once.

        A pattern matches every module name that ends with it. Algorithms whose selection is not a
        flat pattern list (AWQ's ``scaling_layers`` groups resolve by prev_op/inp, which fnmatch
        cannot express) construct a ``SelectionPlan`` directly: same storage, different matcher.
        """
        if patterns.keys() != module_names.keys():
            mismatched = sorted(patterns.keys() ^ module_names.keys())
            raise ValueError(f"{algorithm}: patterns and module_names must name the same groups, got {mismatched}.")

        groups: dict[str, dict[str, tuple[str, ...]]] = {}
        for group, group_patterns in patterns.items():
            names = tuple(module_names[group])
            groups[group] = {
                pattern: tuple(fnmatch.filter(names, "*" + pattern)) for pattern in dict.fromkeys(group_patterns)
            }
        return cls(algorithm=algorithm, kind=kind, groups=groups)

    def _block(self, pattern: str) -> str:
        return self._blocks.get(pattern) or pattern.rpartition(".")[0]

    def validate(self) -> None:
        """Warn about patterns that matched no modules where that is a mistake (see the module docstring)."""
        groups_configuring: Counter[str] = Counter()  # pattern -> number of groups that have it
        matched_in_any_group = {
            pattern
            for pattern_matches in self.groups.values()
            for pattern, matched in pattern_matches.items()
            if matched
        }
        reported: defaultdict[str, list[str]] = defaultdict(list)  # pattern -> groups it is reported in
        for group, pattern_matches in self.groups.items():
            blocks_matched_here = {self._block(pattern) for pattern, matched in pattern_matches.items() if matched}
            for pattern, matched in pattern_matches.items():
                groups_configuring[pattern] += 1
                if matched:
                    continue
                if pattern not in matched_in_any_group or self._block(pattern) in blocks_matched_here:
                    reported[pattern].append(group)
        if not reported:
            return

        lines = [
            f"  {pattern!r}: no match in {len(groups)} of {groups_configuring[pattern]} groups, e.g. {groups[:3]}"
            for pattern, groups in reported.items()
        ]
        logger.warning(
            f"{self.algorithm}: {len(reported)} {self.kind} pattern(s) matched no modules. A pattern is listed "
            f"when it matched nowhere, or when other patterns of the same block matched in that group.\n"
            + "\n".join(lines)
        )
