#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Checkpoint export/reload for BLASST (skip-softmax) calibration results.

Splits writing calibration metadata into a checkpoint (``export_sparse_attention_config``)
from resolving it back at load/serving time (``load_sparse_attention_config_from_checkpoint`` /
``resolve_layer_sparse_config``). This module has no dependency on ATOM or any serving stack: it
only writes/reads the ``sparse_attention_config`` block, using the ``config_groups``
schema built by :func:`~quark.contrib.attention_sparsity.config.build_sparse_attention_config_dict`.
"""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Any

import torch

from quark.contrib.attention_sparsity.config import SparseAttentionAttributeConfig, build_sparse_attention_config_dict

__all__ = [
    "export_sparse_attention_config",
    "load_sparse_attention_config_from_checkpoint",
    "resolve_layer_sparse_config",
]


def export_sparse_attention_config(
    model: torch.nn.Module,
    sparse_cfg: dict[str, SparseAttentionAttributeConfig],
) -> None:
    """
    Attach calibrated BLASST config groups to a model's HF config, under
    ``sparse_attention_config``, analogous to how Quark's quantization exporters set
    ``model.config.update({"quantization_config": ...})``.

    This only updates the in-memory ``model.config``; writing it to disk (``config.json``)
    is left to the caller's usual checkpoint-saving path (e.g. ``model.config.save_pretrained``
    or Quark's own safetensors exporter).

    :param torch.nn.Module model: A model exposing a HF-style ``config`` attribute with an
        ``update()`` method.
    :param dict[str, SparseAttentionAttributeConfig] sparse_cfg: Named config groups, as
        returned by :class:`~quark.contrib.attention_sparsity.api.ModelSparseAttentionCalibrator`.
    """
    model.config.update({"sparse_attention_config": build_sparse_attention_config_dict(sparse_cfg)})


def load_sparse_attention_config_from_checkpoint(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    """
    Read the ``sparse_attention_config`` block from a checkpoint's ``config.json``, if present.

    :param str | Path checkpoint_dir: Directory containing ``config.json``.
    :return: The raw ``sparse_attention_config`` dict (``config_groups`` + ``producer``), or
        ``None`` if the checkpoint has no such block.
    :rtype: dict[str, Any] | None
    """
    config_path = Path(checkpoint_dir) / "config.json"
    with open(config_path) as f:
        config = json.load(f)
    result = config.get("sparse_attention_config")
    return result if isinstance(result, dict) else None


def _group_sort_key(indexed_group: tuple[int, str, dict[str, Any]]) -> tuple[Any, ...]:
    idx, name, group = indexed_group
    has_priority = "priority" in group
    # Groups missing priority entirely keep their relative dict order (idx) among each other,
    # since there is nothing to sort them by; only groups that do have an explicit, colliding
    # priority value fall back to the group's name to stay deterministic. If a priority-less
    # group ties with one that does have an explicit priority (e.g. a config.json only
    # partially migrated to the priority field), the explicit one wins: "not has_priority"
    # sorts missing-priority groups (True == 1) after explicit ones (False == 0).
    return (group.get("priority", 0), not has_priority, name if has_priority else idx)


def resolve_layer_sparse_config(layer_name: str, sparse_attention_config: dict[str, Any]) -> dict[str, Any] | None:
    """
    Resolve a layer's BLASST config group by matching ``layer_name`` against each config
    group's ``ignore`` and ``targets`` fnmatch patterns.

    Groups are checked in ``priority`` order (the position each group had in ``sparse_cfg`` at
    export time), not ``config_groups``' own dict iteration order: HF's ``save_pretrained``
    serializes ``config.json`` with ``sort_keys=True``, so dict key order does not survive a
    round trip, but the ``priority`` field written by
    :func:`~quark.contrib.attention_sparsity.config.build_sparse_attention_config_dict` does.
    A group missing ``priority`` entirely (e.g. an in-memory ``sparse_cfg`` dict that was never
    serialized, or a checkpoint written before this field existed) sorts as if it had priority
    0, and keeps its position relative to other groups that are also missing ``priority``
    rather than being reordered alphabetically -- this is what actually preserves such a
    group's real (dict-order-dependent) intent, since there is no ``priority`` to sort by.
    Ties between groups that *do* have an explicit, equal ``priority`` value (e.g. a
    hand-edited ``config.json`` -- :func:`~quark.contrib.attention_sparsity.config.
    build_sparse_attention_config_dict` itself never produces one) instead break on the
    group's name, so resolution stays deterministic regardless of ``config_groups``' own key
    order. If a group missing ``priority`` ties with one that has it set explicitly (e.g. a
    ``config.json`` only partially migrated to this field), the explicit one wins. Within a
    group, a match against ``ignore`` takes precedence over ``targets`` (the layer is left
    dense/unmatched). The first group with a ``targets`` match wins.

    :param str layer_name: Fully-qualified layer name (e.g. ``"model.layers.3.self_attn"``).
    :param dict[str, Any] sparse_attention_config: The dict returned by
        :func:`load_sparse_attention_config_from_checkpoint` (or
        :func:`~quark.contrib.attention_sparsity.config.build_sparse_attention_config_dict`).
    :return: The matched group's raw dict (``algorithm``, ``threshold_scale_factor``,
        ``target_sparsity``, ...), or ``None`` if no group matches (dense fallback).
    :rtype: dict[str, Any] | None
    """
    config_groups = sparse_attention_config.get("config_groups", {})
    indexed_groups = [(idx, name, group) for idx, (name, group) in enumerate(config_groups.items())]
    ordered_groups = [group for _, _, group in sorted(indexed_groups, key=_group_sort_key)]
    for group in ordered_groups:
        if any(fnmatch.fnmatch(layer_name, pattern) for pattern in group.get("ignore", [])):
            continue
        if any(fnmatch.fnmatch(layer_name, pattern) for pattern in group.get("targets", [])):
            return group
    return None
