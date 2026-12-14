#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Supported DSpark and DFlash2 targets: one frozen :class:`TargetSpec` per verifier.
A recipe selects its target via the pinned ``model.revision`` (``--base_model`` replaces the path).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.config import DFlash2Settings, DSparkSettings
from quark.experimental.speculative_decoding.dflash_family import pins
from quark.experimental.speculative_decoding.dflash_family.geometry import (
    QWEN3_4B_ARCHITECTURES,
    QWEN3_4B_EMBEDDING_KEY,
    QWEN3_4B_GEOMETRY,
    QWEN3_4B_LAST_TOKEN_ID,
    QWEN3_4B_LAYER_KEY_PREFIX,
    QWEN3_4B_MODEL_TYPE,
    QWEN3_4B_NORM_KEY,
    QWEN3_8_27B_ARCHITECTURES,
    QWEN3_8_27B_GEOMETRY,
    QWEN3_8_27B_LAST_TOKEN_ID,
    QWEN3_8_27B_MODEL_TYPE,
    DraftShape,
    TargetCheck,
    TargetGeometry,
    build_draft_config,
    check_target,
)


@dataclasses.dataclass(frozen=True)
class TargetSpec:
    """Everything the DFlash-family pipeline needs to know about one verifier.
    Treat the mappings as read-only (plain dicts so :func:`dataclasses.asdict` can copy them).
    Per-method values (draft shape, export profile, control) are keyed by method name.
    """

    hf_id: str
    revision: str
    file_sha256: Mapping[str, str]
    architectures: tuple[str, ...]
    model_type: str
    layer_key_prefix: str
    geometry: TargetGeometry
    # Largest id the tokenizer can emit; the mask token must lie above it.
    last_token_id: int
    # Per method; ``None`` (or absent): the draft layers copy the target's shape.
    draft_shapes: Mapping[str, DraftShape | None]
    embedding_key: str
    lm_head_key: str
    norm_key: str
    # Ids below the special-token block: random GPU-check inputs stay inside it.
    regular_vocab: int
    eos_token_ids: tuple[int, ...]
    # Extra ``vllm serve`` flags for every server that loads this target.
    serve_args: tuple[str, ...]
    # Extra TorchSpec ``inference.vllm.extra_args`` for the hidden-state extractor.
    extractor_extra_args: Mapping[str, Any]
    # Per method ``export_draft.py`` / ``validate_export.py`` ``--profile``.
    export_profiles: Mapping[str, str]
    # Public positive controls per method, ``(repo id, revision)``, or absent.
    official_controls: Mapping[str, tuple[str, str]]

    @property
    def name(self) -> str:
        """The snapshot directory name under ``execution.models_dir`` (``Qwen3-4B``)."""
        return Path(self.hf_id).name

    @property
    def label(self) -> str:
        return f"{self.hf_id}@{self.revision[:7]}"

    def export_profile(self, method: str) -> str:
        return self.export_profiles[method]

    def official_control(self, method: str) -> tuple[str, str] | None:
        """The public positive control of ``method`` on this target, if one exists."""
        return self.official_controls.get(method)

    def check(self, model_dir: Path, *, embedding_key: str, lm_head_key: str, norm_key: str) -> TargetCheck:
        """:func:`.geometry.check_target` against this target's architecture, geometry and tokenizer."""
        return check_target(
            model_dir,
            embedding_key=embedding_key,
            lm_head_key=lm_head_key,
            norm_key=norm_key,
            expected=self.geometry,
            expected_last_token_id=self.last_token_id,
            architectures=self.architectures,
            model_type=self.model_type,
            layer_key_prefix=self.layer_key_prefix,
            label=self.hf_id,
        )

    def draft_config(self, algorithm: DSparkSettings | DFlash2Settings, method: str) -> dict[str, Any]:
        """The TorchSpec training draft JSON of ``algorithm`` (of ``method``) on this target."""
        return build_draft_config(algorithm, self.geometry, self.draft_shapes.get(method))


QWEN3_4B = TargetSpec(
    hf_id=pins.QWEN3_4B_HF_ID,
    revision=pins.QWEN3_4B_REVISION,
    file_sha256=dict(pins.QWEN3_4B_FILE_SHA256),
    architectures=QWEN3_4B_ARCHITECTURES,
    model_type=QWEN3_4B_MODEL_TYPE,
    layer_key_prefix=QWEN3_4B_LAYER_KEY_PREFIX,
    geometry=QWEN3_4B_GEOMETRY,
    last_token_id=QWEN3_4B_LAST_TOKEN_ID,
    draft_shapes={},
    embedding_key=QWEN3_4B_EMBEDDING_KEY,
    lm_head_key=QWEN3_4B_EMBEDDING_KEY,
    norm_key=QWEN3_4B_NORM_KEY,
    regular_vocab=151643,
    eos_token_ids=(151645, 151643),
    serve_args=(),
    extractor_extra_args={},
    export_profiles={"dspark": "qwen3-4b", "dflash2": "qwen3-4b"},
    official_controls={"dspark": pins.OFFICIAL_DSPARK_CONTROL, "dflash2": pins.REDHAT_DFLASH2_CONTROL},
)

# Language-model ``text_config`` geometry (vision tower never loaded). DSpark taps are five
# full-attention layers (3 mod 4); Gated-DeltaNet layers keep no per-token states.
# The DSpark draft is TorchSpec's reference Qwen3.8-27B shape at the pin; DFlash2's mirrors the target.
QWEN3_8_27B = TargetSpec(
    hf_id=pins.QWEN3_8_27B_HF_ID,
    revision=pins.QWEN3_8_27B_REVISION,
    file_sha256=dict(pins.QWEN3_8_27B_FILE_SHA256),
    architectures=QWEN3_8_27B_ARCHITECTURES,
    model_type=QWEN3_8_27B_MODEL_TYPE,
    layer_key_prefix="model.language_model.layers",
    geometry=QWEN3_8_27B_GEOMETRY,
    last_token_id=QWEN3_8_27B_LAST_TOKEN_ID,
    draft_shapes={
        "dspark": DraftShape(intermediate_size=8192, num_attention_heads=40, num_key_value_heads=8, head_dim=128)
    },
    embedding_key="model.language_model.embed_tokens.weight",
    lm_head_key="lm_head.weight",
    norm_key="model.language_model.norm.weight",
    regular_vocab=248044,
    eos_token_ids=(248046, 248044),
    serve_args=("--language-model-only",),
    extractor_extra_args={"language_model_only": True, "enforce_eager": True},
    export_profiles={"dspark": "qwen3-8-27b", "dflash2": "generic"},
    # No public draft exists for this target: its quality gate
    # is a fixed AL floor and the official-draft controls do not apply.
    official_controls={},
)

TARGETS: tuple[TargetSpec, ...] = (QWEN3_4B, QWEN3_8_27B)
DEFAULT_TARGET = QWEN3_4B


def supported() -> str:
    """``hf_id@revision`` of every supported target, for error messages."""
    return ", ".join(spec.label for spec in TARGETS)


def for_revision(revision: str) -> TargetSpec:
    """The target pinned at ``revision`` (``model.revision`` of a recipe).

    :raises ValueError: If no supported target has that revision.
    """
    for spec in TARGETS:
        if spec.revision == revision:
            return spec
    raise ValueError(
        f"model.revision={revision!r} contradicts the plan: it is not a supported DFlash-family target revision; "
        f"supported: {supported()}"
    )


def for_hf_id(hf_id: str) -> TargetSpec | None:
    """The target with Hugging Face id ``hf_id``, or ``None``."""
    return next((spec for spec in TARGETS if spec.hf_id == hf_id), None)


def for_snapshot(model_dir: Path) -> TargetSpec:
    """The target a local snapshot is, by its ``config.json`` hash, else by directory name (the 4B by default)."""
    config = Path(model_dir) / "config.json"
    if config.is_file():
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        for spec in TARGETS:
            if spec.file_sha256.get("config.json") == digest:
                return spec
    return next((spec for spec in TARGETS if spec.name == Path(model_dir).name), DEFAULT_TARGET)
