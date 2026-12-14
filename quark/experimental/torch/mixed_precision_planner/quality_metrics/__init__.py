#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Pluggable quality metrics for the Plan Selection stage."""

from ..mixed_precision_strategy import QualityMetricName
from .base import MetricInputs, MetricResult, NoOptions, QualityMetricImpl, missing_capabilities
from .gsm8k import Gsm8kMetric, Gsm8kOptions
from .kl import KlMetric
from .ppl import PplMetric, measure_ppl, ppl_from_logprobs

# Every QualityMetricName value must map to the class that implements it.
QUALITY_METRICS: dict[QualityMetricName, type[QualityMetricImpl]] = {
    QualityMetricName.PPL: PplMetric,
    QualityMetricName.KL: KlMetric,
    QualityMetricName.GSM8K: Gsm8kMetric,
}

__all__ = [
    "QUALITY_METRICS",
    "Gsm8kMetric",
    "Gsm8kOptions",
    "KlMetric",
    "MetricInputs",
    "MetricResult",
    "NoOptions",
    "PplMetric",
    "QualityMetricImpl",
    "measure_ppl",
    "missing_capabilities",
    "ppl_from_logprobs",
]
