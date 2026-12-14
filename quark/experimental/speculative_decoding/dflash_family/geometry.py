#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Target geometry assertions and the TorchSpec draft JSON for DSpark and DFlash2.

Nothing is guessed: any mismatch with the recipe geometry is an error, and the draft JSON spells out every field."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.config import DFlash2Settings, DSparkSettings

AlgorithmSettings = DSparkSettings | DFlash2Settings


@dataclasses.dataclass(frozen=True)
class TargetGeometry:
    """The target-model facts a DFlash-family draft is built around."""

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_hidden_layers: int
    vocab_size: int
    rope_theta: float
    rms_norm_eps: float
    max_position_embeddings: int
    tie_word_embeddings: bool


QWEN3_4B_GEOMETRY = TargetGeometry(
    hidden_size=2560,
    intermediate_size=9728,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    num_hidden_layers=36,
    vocab_size=151936,
    rope_theta=1_000_000.0,
    rms_norm_eps=1e-6,
    max_position_embeddings=40960,
    tie_word_embeddings=True,
)
QWEN3_4B_ARCHITECTURES = ("Qwen3ForCausalLM",)
QWEN3_4B_MODEL_TYPE = "qwen3"
# ``</think>``; 151669 is the first padded embedding row after it.
QWEN3_4B_LAST_TOKEN_ID = 151668
QWEN3_4B_EMBEDDING_KEY = "model.embed_tokens.weight"
QWEN3_4B_NORM_KEY = "model.norm.weight"
QWEN3_4B_LAYER_KEY_PREFIX = "model.layers"
QWEN3_8_27B_GEOMETRY = TargetGeometry(
    hidden_size=5120,
    intermediate_size=17408,
    num_attention_heads=24,
    num_key_value_heads=4,
    head_dim=256,
    num_hidden_layers=64,
    vocab_size=248320,
    rope_theta=10_000_000.0,
    rms_norm_eps=1e-6,
    max_position_embeddings=262144,
    tie_word_embeddings=False,
)
QWEN3_8_27B_ARCHITECTURES = ("Qwen3_5ForConditionalGeneration",)
QWEN3_8_27B_MODEL_TYPE = "qwen3_5"
# Tokenizer ends at 248076 (</think> is 248069); 248077 is the first padded embedding row.
QWEN3_8_27B_LAST_TOKEN_ID = 248076
_UNTIED_LM_HEAD_KEY = "lm_head.weight"


@dataclasses.dataclass(frozen=True)
class DraftShape:
    """Draft attention/MLP shape when it does not mirror the target's.

    Hybrid targets (e.g. Qwen3.8-27B) get plain Qwen3 draft layers of the target width."""

    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int


@dataclasses.dataclass(frozen=True)
class TargetCheck:
    """Result of :func:`check_target`: what was verified and against which bytes."""

    model_dir: Path
    geometry: TargetGeometry
    embedding_key: str
    lm_head_key: str
    norm_key: str
    max_token_id: int
    config_sha256: str
    index_sha256: str


def load_target_config(model_dir: Path) -> dict[str, Any]:
    return _read_json(Path(model_dir) / "config.json")


def load_weight_map(model_dir: Path) -> dict[str, str]:
    """Read the tensor-name -> shard map of ``model.safetensors.index.json``."""
    index = _read_json(Path(model_dir) / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{model_dir}/model.safetensors.index.json has no weight_map")
    return {str(key): str(value) for key, value in weight_map.items()}


def target_geometry(config: Mapping[str, Any]) -> TargetGeometry:
    """Parse the geometry fields of a Hugging Face ``config.json``.

    ``rope_theta`` may be top-level or in ``rope_parameters``; disagreeing values are refused."""
    text = config.get("text_config")
    source = text if isinstance(text, Mapping) else config
    missing = [
        name
        for name in ("hidden_size", "intermediate_size", "num_attention_heads", "num_hidden_layers", "vocab_size")
        if name not in source
    ]
    if missing:
        raise ValueError(f"target config.json lacks {', '.join(missing)}")
    heads = int(source["num_attention_heads"])
    hidden = int(source["hidden_size"])
    return TargetGeometry(
        hidden_size=hidden,
        intermediate_size=int(source["intermediate_size"]),
        num_attention_heads=heads,
        num_key_value_heads=int(source.get("num_key_value_heads") or heads),
        head_dim=int(source.get("head_dim") or hidden // heads),
        num_hidden_layers=int(source["num_hidden_layers"]),
        vocab_size=int(source["vocab_size"]),
        rope_theta=_rope_theta(source),
        rms_norm_eps=float(source.get("rms_norm_eps", float("nan"))),
        max_position_embeddings=int(source.get("max_position_embeddings", 0)),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", source.get("tie_word_embeddings", False))),
    )


def tokenizer_max_token_id(model_dir: Path) -> int:
    """Largest token id the tokenizer can emit (base vocabulary plus added tokens)."""
    model_dir = Path(model_dir)
    ids: list[int] = []
    tokenizer_config = model_dir / "tokenizer_config.json"
    vocab = model_dir / "vocab.json"
    if tokenizer_config.is_file() and vocab.is_file():
        ids += [int(key) for key in _read_json(tokenizer_config).get("added_tokens_decoder", {})]
        ids += [int(value) for value in _read_json(vocab).values()]
    else:
        tokenizer = model_dir / "tokenizer.json"
        if not tokenizer.is_file():
            raise ValueError(f"{model_dir} has no tokenizer files to bound the mask token against")
        data = _read_json(tokenizer)
        ids += [int(token["id"]) for token in data.get("added_tokens", [])]
        ids += [int(value) for value in data.get("model", {}).get("vocab", {}).values()]
    if not ids:
        raise ValueError(f"{model_dir} tokenizer files define no token ids")
    return max(ids)


def check_target(
    model_dir: Path,
    *,
    embedding_key: str,
    lm_head_key: str,
    norm_key: str,
    expected: TargetGeometry = QWEN3_4B_GEOMETRY,
    expected_last_token_id: int | None = QWEN3_4B_LAST_TOKEN_ID,
    architectures: tuple[str, ...] = QWEN3_4B_ARCHITECTURES,
    model_type: str = QWEN3_4B_MODEL_TYPE,
    layer_key_prefix: str = QWEN3_4B_LAYER_KEY_PREFIX,
    label: str = "Qwen3-4B",
) -> TargetCheck:
    """Assert that ``model_dir`` is the BF16 ``label`` target the recipe was built for, listing every mismatch.

    Checks architecture, geometry, tied embeddings, decoder layers, TorchSpec weight keys and the tokenizer's last id.
    """
    model_dir = Path(model_dir)
    config = load_target_config(model_dir)
    weight_map = load_weight_map(model_dir)
    errors: list[str] = []
    found = tuple(config.get("architectures") or ())
    if found != tuple(architectures) or config.get("model_type") != model_type:
        errors.append(
            f"architectures/model_type are {list(found)}/{config.get('model_type')!r}, "
            f"expected {list(architectures)}/{model_type!r}"
        )
    try:
        geometry = target_geometry(config)
    except ValueError as error:
        raise ValueError(f"{model_dir}: {error}") from error
    for field in dataclasses.fields(TargetGeometry):
        got, want = getattr(geometry, field.name), getattr(expected, field.name)
        same = math.isclose(got, want, rel_tol=1e-12) if isinstance(want, float) else got == want
        if not same:
            errors.append(f"{field.name} is {got!r}, expected {want!r}")
    errors += _layer_coverage_errors(weight_map, geometry.num_hidden_layers, layer_key_prefix)
    errors += weight_key_errors(
        weight_map,
        embedding_key=embedding_key,
        lm_head_key=lm_head_key,
        norm_key=norm_key,
        tie_word_embeddings=geometry.tie_word_embeddings,
    )
    max_token_id = -1
    if expected_last_token_id is not None:
        max_token_id = tokenizer_max_token_id(model_dir)
        if max_token_id != expected_last_token_id:
            errors.append(f"tokenizer's last token id is {max_token_id}, expected {expected_last_token_id}")
    if errors:
        raise ValueError(f"{model_dir} is not the expected {label} target: " + "; ".join(errors))
    return TargetCheck(
        model_dir=model_dir,
        geometry=geometry,
        embedding_key=embedding_key,
        lm_head_key=lm_head_key,
        norm_key=norm_key,
        max_token_id=max_token_id,
        config_sha256=_sha256(model_dir / "config.json"),
        index_sha256=_sha256(model_dir / "model.safetensors.index.json"),
    )


def weight_key_errors(
    weight_map: Collection[str],
    *,
    embedding_key: str,
    lm_head_key: str,
    norm_key: str,
    tie_word_embeddings: bool = True,
) -> list[str]:
    """Problems with the embedding / LM-head / norm keys TorchSpec will load.

    TorchSpec has no tied-embedding fallback: a missing ``lm_head_key`` raises ``KeyError`` after FSDP init."""
    errors = [
        f"{role} key {key!r} is not in the safetensors index"
        for role, key in (("embedding", embedding_key), ("lm_head", lm_head_key), ("norm", norm_key))
        if key not in weight_map
    ]
    if tie_word_embeddings and _UNTIED_LM_HEAD_KEY not in weight_map and lm_head_key != embedding_key:
        errors.append(
            f"the target ties its embeddings (no {_UNTIED_LM_HEAD_KEY}); lm_head_key must be the embedding key "
            f"{embedding_key!r}, got {lm_head_key!r}"
        )
    return errors


def check_target_layer_ids(
    target_layer_ids: tuple[int, ...] | list[int], *, num_target_layers: int, expected_count: int
) -> None:
    """Taps must be strictly ascending, in range, and as many as the trainer splits by."""
    ids = list(target_layer_ids)
    if len(ids) != expected_count:
        raise ValueError(f"expected {expected_count} target layer ids, got {ids}")
    if ids != sorted(set(ids)):
        raise ValueError(f"target layer ids must be strictly ascending, got {ids}")
    if ids[0] < 0 or ids[-1] >= num_target_layers:
        raise ValueError(f"target layer ids must lie in [0, {num_target_layers}), got {ids}")


def check_mask_token_id(mask_token_id: int, *, vocab_size: int, max_token_id: int) -> None:
    """The mask token must be an embedding row no tokenizer output can produce."""
    if not max_token_id < mask_token_id < vocab_size:
        raise ValueError(
            f"mask_token_id={mask_token_id} must be above the last tokenizer id {max_token_id} "
            f"and below vocab_size {vocab_size}"
        )


def build_draft_config(
    algorithm: AlgorithmSettings,
    geometry: TargetGeometry = QWEN3_4B_GEOMETRY,
    draft_shape: DraftShape | None = None,
) -> dict[str, Any]:
    """Return the TorchSpec training draft JSON for ``algorithm`` on ``geometry`` (every field explicit).

    DSpark keeps ``block_size`` but never ``sample_from_anchor``.

    :raises ValueError: If the taps or mask token do not fit the geometry.
    """
    check_target_layer_ids(
        algorithm.target_layer_ids,
        num_target_layers=geometry.num_hidden_layers,
        expected_count=len(algorithm.target_layer_ids),
    )
    if not 0 <= algorithm.mask_token_id < geometry.vocab_size:
        raise ValueError(f"mask_token_id={algorithm.mask_token_id} is outside the vocabulary {geometry.vocab_size}")
    layers = algorithm.num_draft_layers
    shape = draft_shape or DraftShape(
        intermediate_size=geometry.intermediate_size,
        num_attention_heads=geometry.num_attention_heads,
        num_key_value_heads=geometry.num_key_value_heads,
        head_dim=geometry.head_dim,
    )
    common: dict[str, Any] = {
        "hidden_size": geometry.hidden_size,
        "intermediate_size": shape.intermediate_size,
        "num_hidden_layers": layers,
        "num_attention_heads": shape.num_attention_heads,
        "num_key_value_heads": shape.num_key_value_heads,
        "head_dim": shape.head_dim,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "vocab_size": geometry.vocab_size,
        # Full vocabulary: pruning is rejected.
        "draft_vocab_size": geometry.vocab_size,
        "rms_norm_eps": geometry.rms_norm_eps,
        "max_position_embeddings": geometry.max_position_embeddings,
        "rope_theta": geometry.rope_theta,
        "num_target_layers": len(algorithm.target_layer_ids),
        "target_num_hidden_layers": geometry.num_hidden_layers,
        "target_hidden_size": geometry.hidden_size,
        "layer_types": ["full_attention"] * layers,
        "tie_word_embeddings": False,
    }
    if isinstance(algorithm, DSparkSettings):
        return {
            "architectures": ["Qwen3DSparkModel"],
            "model_type": "qwen3_dspark",
            **common,
            "target_layer_ids": list(algorithm.target_layer_ids),
            "mask_token_id": algorithm.mask_token_id,
            "markov_rank": algorithm.markov_rank,
            "markov_head_type": algorithm.markov_head_type,
            "enable_confidence_head": algorithm.enable_confidence_head,
            "confidence_head_with_markov": algorithm.confidence_head_with_markov,
            "block_size": algorithm.block_size,
        }
    if geometry.hidden_size % algorithm.conv_group_size:
        raise ValueError(
            f"dflash2.conv_group_size={algorithm.conv_group_size} must divide hidden_size {geometry.hidden_size}"
        )
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3_dflash2",
        **common,
        "is_causal": False,
        "dflash_config": {
            "block_size": algorithm.block_size,
            "conv_kernel_size": algorithm.conv_kernel_size,
            "conv_group_size": algorithm.conv_group_size,
            "selector_rank": algorithm.selector_rank,
            "selector_top_k": algorithm.selector_top_k,
            "target_layer_ids": list(algorithm.target_layer_ids),
            "mask_token_id": algorithm.mask_token_id,
        },
    }


def draft_block_size(draft: Mapping[str, Any]) -> int | None:
    """The block size a training draft JSON declares."""
    nested = draft.get("dflash_config")
    value = nested.get("block_size") if isinstance(nested, Mapping) else draft.get("block_size")
    return None if value is None else int(value)


def draft_target_layer_ids(draft: Mapping[str, Any]) -> list[int] | None:
    """The taps a training draft JSON declares."""
    nested = draft.get("dflash_config")
    value = nested.get("target_layer_ids") if isinstance(nested, Mapping) else draft.get("target_layer_ids")
    return None if value is None else [int(layer) for layer in value]


def check_draft_config(
    draft: Mapping[str, Any],
    algorithm: AlgorithmSettings,
    geometry: TargetGeometry = QWEN3_4B_GEOMETRY,
    draft_shape: DraftShape | None = None,
) -> None:
    """Assert that a draft JSON (e.g. reread from disk) is exactly what the recipe implies."""
    if contains_key(draft, "sample_from_anchor"):
        raise ValueError("a training draft config must not carry sample_from_anchor (serving-only field)")
    expected = build_draft_config(algorithm, geometry, draft_shape)
    if dict(draft) != expected:
        changed = sorted(key for key in set(expected) | set(draft) if draft.get(key) != expected.get(key))
        raise ValueError(f"draft config differs from the {algorithm.method} recipe in: {', '.join(changed)}")


def contains_key(value: Any, key: str) -> bool:
    """True if ``key`` appears as a mapping key anywhere inside ``value``."""
    if isinstance(value, Mapping):
        return key in value or any(contains_key(item, key) for item in value.values())
    if isinstance(value, list | tuple):
        return any(contains_key(item, key) for item in value)
    return False


def draft_config_bytes(draft: Mapping[str, Any]) -> bytes:
    """The exact bytes :func:`write_draft_config` writes (stable key order)."""
    return (json.dumps(draft, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_draft_config(path: Path, draft: Mapping[str, Any]) -> str:
    """Write ``draft`` as stable JSON (atomically) and return its sha256."""
    data = draft_config_bytes(draft)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _rope_theta(config: Mapping[str, Any]) -> float:
    top = config.get("rope_theta")
    params = config.get("rope_parameters")
    nested = params.get("rope_theta") if isinstance(params, Mapping) else None
    if top is not None and nested is not None and float(top) != float(nested):
        raise ValueError(f"conflicting rope_theta: {top} at the top level, {nested} in rope_parameters")
    value = top if top is not None else nested
    if value is None:
        raise ValueError("target config.json declares no rope_theta")
    return float(value)


def _layer_coverage_errors(
    weight_map: Collection[str], num_layers: int, layer_key_prefix: str = QWEN3_4B_LAYER_KEY_PREFIX
) -> list[str]:
    present: set[int] = set()
    head = layer_key_prefix.split(".")
    for key in weight_map:
        parts = key.split(".")
        index = parts[len(head)] if len(parts) > len(head) + 1 else ""
        if parts[: len(head)] == head and index.isdigit():
            present.add(int(index))
    expected = set(range(num_layers))
    if present != expected:
        missing = sorted(expected - present)
        extra = sorted(present - expected)
        return [
            f"safetensors index decoder layers differ from num_hidden_layers={num_layers} "
            f"(missing {missing[:8]}, unexpected {extra[:8]})"
        ]
    return []


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
    except FileNotFoundError as error:
        raise ValueError(f"missing {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
