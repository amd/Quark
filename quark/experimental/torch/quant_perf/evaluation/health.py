# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Conservative baseline diagnosis from model-card facts and saved evaluations."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from quark.experimental.torch.quant_perf.session.spec import EvalProfile


def model_card_reference(text: str) -> tuple[float, str] | None:
    """Read a single explicit GSM8K score; ambiguous comparisons are skipped."""
    references = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|") or not any(re.search(r"\bgsm8k\b", cell, re.I) for cell in cells):
            continue
        scores = [cell for cell in cells if re.fullmatch(r"\d+(?:\.\d+)?%?", cell)]
        if len(scores) != 1:
            continue
        score = float(scores[0].rstrip("%"))
        if scores[0].endswith("%") or score > 1:
            score /= 100
        if 0 <= score <= 1:
            references.append((score, next(cell for cell in cells if re.search(r"\bgsm8k\b", cell, re.I))))
    # YAML is optional evidence, not a runtime dependency of health checking.
    if text.startswith("---\n"):
        try:
            metadata = yaml.safe_load(text.split("---", 2)[1]) or {}
            models = metadata.get("model-index", [])
            if len(models) == 1:
                for result in models[0].get("results", []):
                    dataset = result.get("dataset", {})
                    if not re.search(r"\bgsm8k\b", str(dataset), re.I):
                        continue
                    for metric in result.get("metrics", []):
                        if metric.get("type") not in {"exact_match", "accuracy"}:
                            continue
                        score = float(metric["value"])
                        score = score / 100 if score > 1 else score
                        if math.isfinite(score) and 0 <= score <= 1:
                            references.append((score, str(dataset.get("name") or dataset.get("type"))))
        except (ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError):
            pass
    return references[0] if len(references) == 1 else None


def diagnose_baseline(score: float, profile: EvalProfile | None, artifact_dir: str | Path) -> dict[str, Any]:
    """A low score or different public protocol is evidence to inspect, not a bug."""
    result: dict[str, Any] = {
        "status": "low_score_unexplained" if score < 0.5 else "healthy",
        "score": score,
        "faults": [],
        "artifact": str(artifact_dir),
    }
    if profile and profile.reference_score is not None:
        result["reference"] = {
            "score": profile.reference_score,
            "setting": profile.reference_setting,
            "source": profile.source_reference,
            "comparison": "context_only",
        }
    if not artifact_dir or score >= 0.5:
        return result
    extractor = profile.metric.split(",")[-1] if profile else "flexible-extract"
    for path in Path(artifact_dir).glob("**/samples_gsm8k_*.jsonl"):
        try:
            with path.open() as handle:
                for line in handle:
                    sample = json.loads(line)
                    if not isinstance(sample, dict) or sample.get("filter") != extractor:
                        continue
                    responses = sample.get("resps", [])
                    # One generation with an explicit numeric final answer and a failed
                    # extractor is a concrete evaluation fault, unlike an incorrect answer.
                    if (
                        isinstance(responses, list)
                        and len(responses) == 1
                        and isinstance(responses[0], list)
                        and len(responses[0]) == 1
                        and isinstance(responses[0][0], str)
                        and re.search(r"####\s*[+-]?\d[\d,.]*\s*$", responses[0][0])
                        and sample.get("filtered_resps") == ["[invalid]"]
                    ):
                        result.update(status="runtime_fault", faults=["answer_extraction"], sample_artifact=str(path))
                        return result
        except (OSError, ValueError, TypeError):
            continue
    return result
