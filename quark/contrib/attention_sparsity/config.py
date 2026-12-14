#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Attention Sparsity (BLASST / Skip Softmax Attention) Config API for PyTorch.

The ``sparse_attention_config`` checkpoint schema uses named ``config_groups``,
each with an ``algorithm`` name, named threshold-scale-factor coefficients per
phase, and an fnmatch ``targets``/``ignore`` pair to select layers. The schema
has no GPU-architecture axis: the threshold-to-sparsity relationship depends
on the model's attention-score distribution and the phase, not the accelerator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from quark import __version__
from quark.common.config import BaseAlgoConfig, BaseConfigImpl

# Default sweep of skip-softmax thresholds used during calibration to collect
# (scale_factor, sparsity) data points for curve fitting. Not part of the
# exported checkpoint schema -- purely a calibration-time hyperparameter.
DEFAULT_THRESHOLD_TRIALS: list[float] = [
    1e-6,
    1e-5,
    1e-4,
    1e-3,
    5e-3,
    1e-2,
    2e-2,
    3e-2,
    5e-2,
    7e-2,
    0.1,
    0.15,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.75,
    0.9,
    0.99,
]

_SKIP_SOFTMAX_FORMULA = "a * exp(b * target_sparsity)"


@dataclass(eq=True)
class ThresholdScaleFactor(BaseConfigImpl):
    """
    Fitted coefficients for one phase (prefill/decode) of the skip-softmax
    threshold-scale-factor formula ``scale_factor = a * exp(b * target_sparsity)``.

    :param float a: Fitted multiplicative coefficient.
    :param float b: Fitted exponential-rate coefficient.
    """

    a: float
    b: float


@dataclass(eq=True)
class SparseAttentionAttributeConfig(BaseConfigImpl):
    """
    One ``config_groups`` entry: the skip-softmax calibration result for a set of
    attention layers matched by ``targets``/``ignore``.

    :param str algorithm: Sparse attention algorithm name. Only ``"skip_softmax"`` (BLASST) is
        currently supported.
    :param list[str] targets: Fnmatch patterns (or class names) identifying which attention
        layers this group applies to.
    :param dict[str, ThresholdScaleFactor] threshold_scale_factor: Per-phase (``"prefill"``,
        ``"decode"``) fitted coefficients. A phase absent from this dict has not been
        calibrated.
    :param dict[str, float] target_sparsity: Per-phase target sparsity used to derive the
        runtime threshold (``threshold = scale_factor / seq_len``).
    :param list[str] ignore: Fnmatch patterns for layers excluded from this group (dense
        fallback).
    :param int | None block_size: The key-dimension block size (``BLOCK_N``-equivalent) this
        group was calibrated against -- recorded so a consumer can confirm its own kernel's
        tile shape still matches before reusing these coefficients; a mismatch here invalidates
        the fit regardless of how good ``r_squared`` looked at calibration time.
        ``None`` for a group loaded from a checkpoint predating this field.
    :param int | None query_block_size: The query-dimension tile size (``BLOCK_M``-equivalent)
        this group was calibrated against. Same caveat as ``block_size``.
    :param dict[str, Any] kernel_metadata: Free-form, kernel-specific skip-granularity
        parameters beyond ``block_size``/``query_block_size``, for kernels whose skip
        decision depends on more than a simple 2D tile (e.g. ``{"gqa_group_size": 8}`` for a
        kernel like AITER's ``unified_2d`` that packs a GQA group's query heads into one
        physical tile, so a key block is only skippable if every row across every head in
        the group agrees). Not part of the standard calibration path; a consumer should
        treat unrecognized keys as informational and ignore them rather than erroring.
    """

    algorithm: str = "skip_softmax"
    targets: list[str] = field(default_factory=list)
    threshold_scale_factor: dict[str, ThresholdScaleFactor] = field(default_factory=dict)
    target_sparsity: dict[str, float] = field(default_factory=dict)
    ignore: list[str] = field(default_factory=list)
    block_size: int | None = None
    query_block_size: int | None = None
    kernel_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "targets": list(self.targets),
            "block_size": self.block_size,
            "query_block_size": self.query_block_size,
            "kernel_metadata": dict(self.kernel_metadata),
            "threshold_scale_factor": {
                "formula": _SKIP_SOFTMAX_FORMULA,
                **{phase: {"a": coeffs.a, "b": coeffs.b} for phase, coeffs in self.threshold_scale_factor.items()},
            },
            "target_sparsity": dict(self.target_sparsity),
            "ignore": list(self.ignore),
        }


@dataclass
class CalibrationConfig(BaseAlgoConfig):
    """
    Configuration for the BLASST/skip-softmax dynamic-threshold calibration algorithm.

    :param str name: Algorithm name.
    :param dict[str, float] target_sparse_ratio: Per-phase target sparsity to calibrate for.
        A phase whose ratio is ``0.0`` is skipped (left dense).
    :param int chunk_size: Chunked-prefill size to bound memory use; ``-1`` disables chunking.
    :param int num_decode_tokens: Number of manual decode steps measured during decode-phase
        calibration.
    :param list[float] threshold_trials: Threshold values swept in a single calibration forward
        pass to collect ``(scale_factor, sparsity)`` data points.
    :param int block_size: Key-dimension block size used for the skip-decision granularity
        (analogous to a FlashAttention ``BLOCK_N``). Required, no default: this must match
        the real serving kernel's tile size, and a silently-wrong default (e.g. calibrating
        with per-row granularity against a kernel that actually tiles) produces a fit that
        looks fine (good ``r_squared``) but is wrong for that kernel.
    :param int query_block_size: Query-dimension tile size (analogous to a FlashAttention
        ``BLOCK_M``). A key block is only skippable for a query tile if every row within that
        tile agrees, matching the all-or-nothing skip granularity of a real tiled kernel.
        Required, no default, for the same reason as ``block_size``: set this to the real
        deployed kernel's query tile size (e.g. TokenSpeed's GFX950 prefill kernel uses
        ``BLOCK_M=128``/``BLOCK_N=64``), or to ``1`` explicitly if the kernel truly makes
        per-row skip decisions.
    :param bool fit_logspace: If ``True``, fit ``log(scale_factor) = log(a) + b * sparsity``
        (minimizes relative error; useful when ``scale_factor`` spans many orders of
        magnitude). If ``False`` (default), fit in linear space (minimizes absolute error).
    :param dict[str, Any] kernel_metadata: Free-form, kernel-specific skip-granularity
        parameters beyond ``block_size``/``query_block_size``, copied verbatim into the
        exported group's own ``kernel_metadata`` (see
        :class:`SparseAttentionAttributeConfig`). Optional; most kernels don't need this.
    """

    name: str = "skip_softmax_calibration"
    target_sparse_ratio: dict[str, float] = field(default_factory=lambda: {"prefill": 0.5, "decode": 0.5})
    chunk_size: int = -1
    num_decode_tokens: int = 8
    threshold_trials: list[float] = field(default_factory=lambda: list(DEFAULT_THRESHOLD_TRIALS))
    block_size: int = field(kw_only=True)
    query_block_size: int = field(kw_only=True)
    fit_logspace: bool = False
    kernel_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SparseAttentionConfig(BaseConfigImpl):
    """
    Top-level attention-sparsity configuration.

    :param dict[str, SparseAttentionAttributeConfig] sparse_cfg: Named ``config_groups`` entries
        (e.g. ``"group_0"``), each covering a set of attention layers.
    :param CalibrationConfig | None calibration_config: Calibration hyperparameters. ``None``
        means no calibration is to be run (e.g. when loading an already-calibrated checkpoint).
    """

    sparse_cfg: dict[str, SparseAttentionAttributeConfig] = field(default_factory=dict)
    calibration_config: CalibrationConfig | None = None


def build_sparse_attention_config_dict(sparse_cfg: dict[str, SparseAttentionAttributeConfig]) -> dict[str, Any]:
    """
    Build the ``sparse_attention_config`` dict written to a checkpoint's ``config.json``.

    Pure data-shaping: takes already-fitted config groups and produces the
    Model-Optimizer-compatible JSON structure. Does not touch a model or run any calibration.

    Each group's dict gets a ``priority`` field (its position in ``sparse_cfg``): HF's
    ``PretrainedConfig.to_json_string`` serializes with ``sort_keys=True``, so
    ``config_groups``' own key order does not survive a ``save_pretrained``/reload round trip.
    :func:`~quark.contrib.attention_sparsity.export.resolve_layer_sparse_config` sorts by this
    field instead of relying on dict iteration order, so group priority (a specific group
    matching before a catch-all default, for example) is preserved regardless of key order.

    :param dict[str, SparseAttentionAttributeConfig] sparse_cfg: Named config groups to export,
        in priority order (first group with a ``targets`` match wins at resolve time).
    :return: A dict suitable for ``model.config.update({"sparse_attention_config": ...})``.
    :rtype: dict[str, Any]
    """
    config_groups: dict[str, dict[str, Any]] = {}
    for priority, (name, group) in enumerate(sparse_cfg.items()):
        group_dict = group.to_dict()
        group_dict["priority"] = priority
        config_groups[name] = group_dict
    return {
        "config_groups": config_groups,
        "producer": {"name": "quark", "version": __version__},
    }
