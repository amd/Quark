#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Strict pre-deploy validator for DSpark and DFlash2 draft exports.

Fails closed on layout, config, tensors, NaN/Inf and provenance; exit 0 pass, 1 invalid, 2 usage error."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import re
import struct
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

SCHEMA = "dflash_family_export_validation_v1"
MANIFEST_SCHEMA = "dflash_family_export_manifest_v1"
METHODS = ("dspark", "dflash2")
PROFILES = ("qwen3-4b", "qwen3-8-27b", "generic")
VLLM_METHOD = {"dspark": "dspark", "dflash2": "dflash"}
ARCHITECTURE = {"dspark": "Qwen3DSparkModel", "dflash2": "DFlash2DraftModel"}
SERVING_MAX_MODEL_LEN = 16384
TORCHSPEC_COMMIT = "076a738fdd7e64be1495338f055e8188784633c4"
TORCHSPEC_VERSION_TXT = "0.1.0"
# Fixed K=7 for both methods: DSpark proposes from a 7-slot block (anchor first),
# DFlash2 from an 8-token block (1 anchor + 7 proposals; vLLM sizes the conv
# block as 1 + num_speculative_tokens and never checks it against block_size).
NUM_SPECULATIVE_TOKENS = 7
DSPARK_BLOCK_SIZE = 7
DFLASH2_BLOCK_SIZE = 8

# Qwen3-4B draft geometry (DESIGN.md section 6).
QWEN3_4B_GEOMETRY: dict[str, Any] = {
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_hidden_layers": 5,
    "vocab_size": 151936,
    "draft_vocab_size": 151936,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1_000_000.0,
    "target_layer_ids": [1, 9, 17, 25, 33],
    "mask_token_id": 151669,
    "num_target_layers": 36,
}
QWEN3_4B_DSPARK_HEADS: dict[str, Any] = {
    "markov_rank": 256,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
}
QWEN3_4B_DFLASH2_NESTED: dict[str, Any] = {
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
}
QWEN3_4B_TENSOR_COUNT = {"dspark": 63, "dflash2": 81}
QWEN3_4B_PARAMETER_COUNT = {"dspark": 1_004_177_409, "dflash2": 632_360_192}

# Qwen3.8-27B draft geometry: plain Qwen3 draft layers of the target width, not the
# hybrid target's 24 x 256 heads. Taps are full-attention target layers.
QWEN3_8_27B_GEOMETRY: dict[str, Any] = {
    "hidden_size": 5120,
    "intermediate_size": 8192,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_hidden_layers": 5,
    "vocab_size": 248320,
    "draft_vocab_size": 248320,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10_000_000.0,
    "target_layer_ids": [3, 15, 31, 47, 59],
    "mask_token_id": 248077,
    "num_target_layers": 64,
}
QWEN3_8_27B_DSPARK_HEADS: dict[str, Any] = dict(QWEN3_4B_DSPARK_HEADS)
QWEN3_8_27B_TENSOR_COUNT = {"dspark": 63}
QWEN3_8_27B_PARAMETER_COUNT = {"dspark": 2_473_396_737}


@dataclass(frozen=True)
class ProfileRecipe:
    """Exact serving values of one geometry profile."""

    label: str
    geometry: Mapping[str, Any]
    heads: Mapping[str, Mapping[str, Any]]
    tensor_count: Mapping[str, int]
    parameter_count: Mapping[str, int]


PROFILE_RECIPES: dict[str, ProfileRecipe] = {
    "qwen3-4b": ProfileRecipe(
        "Qwen3-4B",
        QWEN3_4B_GEOMETRY,
        {"dspark": QWEN3_4B_DSPARK_HEADS, "dflash2": QWEN3_4B_DFLASH2_NESTED},
        QWEN3_4B_TENSOR_COUNT,
        QWEN3_4B_PARAMETER_COUNT,
    ),
    "qwen3-8-27b": ProfileRecipe(
        "Qwen3.8-27B",
        QWEN3_8_27B_GEOMETRY,
        {"dspark": QWEN3_8_27B_DSPARK_HEADS},
        QWEN3_8_27B_TENSOR_COUNT,
        QWEN3_8_27B_PARAMETER_COUNT,
    ),
}

# Keys that override vLLM's target-layer resolution order (eagle3_utils.py) and
# must never reach a DFlash-family serving config.
LAYER_ID_OVERRIDE_KEYS = ("eagle_aux_hidden_state_layer_ids", "dspark_target_layer_ids")
# Files the export directory may contain besides the weights.
CONFIG_FILE = "config.json"
MANIFEST_FILE = "export_manifest.json"
CONVERT_LOG_FILE = "convert.log"
SINGLE_WEIGHTS_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
_SHARD_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")
_INTERNAL_PREFIXES = ("context_proj.", "context_norm.", "final_norm.", "midlayer.")
_HEADER_LIMIT = 100 * 1024 * 1024
_SCAN_CHUNK = 64 * 1024 * 1024
_DTYPE_SIZES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


class ExportValidationError(ValueError):
    """Raised when an export cannot even be parsed (malformed file, bad JSON)."""


@dataclass(frozen=True)
class TensorInfo:
    """One tensor entry of a safetensors header, with absolute file offsets."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class SafetensorsFile:
    """Parsed and framing-checked safetensors header."""

    path: Path
    metadata: dict[str, str] | None
    tensors: dict[str, TensorInfo]
    data_start: int
    file_size: int


@dataclass(frozen=True)
class _FloatLayout:
    size: int
    exponent_mask: int
    mantissa_mask: int
    candidate_top_bytes: re.Pattern[bytes]
    numpy_dtype: str


# A value is NaN/Inf iff all exponent bits are set (mantissa != 0 -> NaN).
_FLOAT_LAYOUTS = {
    "BF16": _FloatLayout(2, 0x7F80, 0x007F, re.compile(rb"[\x7f\xff]"), "<u2"),
    "F16": _FloatLayout(2, 0x7C00, 0x03FF, re.compile(rb"[\x7c-\x7f\xfc-\xff]"), "<u2"),
    "F32": _FloatLayout(4, 0x7F800000, 0x007FFFFF, re.compile(rb"[\x7f\xff]"), "<u4"),
    "F64": _FloatLayout(8, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF, re.compile(rb"[\x7f\xff]"), "<u8"),
}


@dataclass
class Check:
    """Outcome of one validation rule."""

    name: str
    status: str
    detail: str = ""
    data: Any = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "status": self.status}
        if self.detail:
            out["detail"] = self.detail
        if self.data is not None:
            out["data"] = self.data
        return out


@dataclass
class ValidationOptions:
    """Inputs of :func:`validate_export` beyond the directory itself."""

    method: str
    profile: str = "qwen3-4b"
    max_model_len: int = SERVING_MAX_MODEL_LEN
    target_model_path: Path | None = None
    training_draft_config: Path | None = None
    aux_layers: tuple[int, ...] | None = None
    convert_log: Path | None = None
    require_convert_log: bool = True
    require_manifest: bool = False
    expect_content_address: bool = False
    expected_torchspec_commit: str | None = None
    finite_scan: str = "auto"
    embedding_key: str = "model.embed_tokens.weight"


@dataclass
class _Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, ok: bool, detail: str = "", data: Any = None, *, warn_only: bool = False) -> bool:
        """Record a rule; ``detail``/``data`` describe the failure and are dropped when it passes."""
        if ok:
            self.checks.append(Check(name, "pass"))
        else:
            self.checks.append(Check(name, "warn" if warn_only else "fail", detail, data))
        return ok

    def info(self, name: str, detail: str = "", data: Any = None) -> None:
        self.checks.append(Check(name, "info", detail, data))

    @property
    def failures(self) -> list[Check]:
        return [check for check in self.checks if check.status == "fail"]

    @property
    def warnings(self) -> list[Check]:
        return [check for check in self.checks if check.status == "warn"]


# ── generic helpers ─────────────────────────────────────────────────────────


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Streaming sha256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def content_digest(file_hashes: Mapping[str, str]) -> str:
    """Content address of an export: sha256 over sorted ``name\\tsha256`` lines.

    Only the files vLLM loads (config and weights) take part."""
    lines = "".join(f"{name}\t{file_hashes[name]}\n" for name in sorted(file_hashes))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def find_key_paths(value: Any, key: str, path: str = "$") -> list[str]:
    """JSON paths of every occurrence of ``key`` in nested dicts/lists."""
    found: list[str] = []
    if isinstance(value, Mapping):
        for name, item in value.items():
            child = f"{path}.{name}"
            if name == key:
                found.append(child)
            found.extend(find_key_paths(item, key, child))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(find_key_paths(item, key, f"{path}[{index}]"))
    return found


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _close(actual: Any, expected: float, rel: float = 1e-9) -> bool:
    return _is_number(actual) and math.isclose(float(actual), expected, rel_tol=rel, abs_tol=0.0)


def _load_json(path: Path, what: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportValidationError(f"cannot read {what} {path}: {exc}") from exc


# ── safetensors framing ─────────────────────────────────────────────────────


def read_safetensors_header(path: Path) -> SafetensorsFile:
    """Parse a safetensors header and check its framing.

    Checks the length prefix, JSON header, dtypes, shapes, byte sizes and that data offsets tile the data exactly."""
    path = Path(path)
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ExportValidationError(f"{path.name}: shorter than the 8-byte safetensors header length")
        (header_len,) = struct.unpack("<Q", raw)
        if header_len < 2 or header_len > min(_HEADER_LIMIT, file_size - 8):
            raise ExportValidationError(f"{path.name}: implausible safetensors header length {header_len}")
        header_bytes = handle.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExportValidationError(f"{path.name}: safetensors header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ExportValidationError(f"{path.name}: safetensors header is not a JSON object")
    metadata = header.pop("__metadata__", None)
    if metadata is not None and (
        not isinstance(metadata, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())
    ):
        raise ExportValidationError(f"{path.name}: __metadata__ must map strings to strings")
    data_start = 8 + header_len
    tensors: dict[str, TensorInfo] = {}
    spans: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if not isinstance(info, dict) or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ExportValidationError(f"{path.name}: malformed entry for tensor {name!r}")
        dtype, shape, offsets = info["dtype"], info["shape"], info["data_offsets"]
        if dtype not in _DTYPE_SIZES:
            raise ExportValidationError(f"{path.name}: tensor {name!r} has unknown dtype {dtype!r}")
        if not isinstance(shape, list) or not all(_is_int(dim) and dim >= 0 for dim in shape):
            raise ExportValidationError(f"{path.name}: tensor {name!r} has an invalid shape {shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(_is_int(offset) for offset in offsets)
            or not 0 <= offsets[0] <= offsets[1]
        ):
            raise ExportValidationError(f"{path.name}: tensor {name!r} has invalid data_offsets {offsets!r}")
        begin, end = offsets
        expected = _DTYPE_SIZES[dtype] * math.prod(shape)
        if end - begin != expected:
            raise ExportValidationError(
                f"{path.name}: tensor {name!r} spans {end - begin} bytes but {dtype}{shape} needs {expected}"
            )
        tensors[name] = TensorInfo(name, dtype, tuple(shape), data_start + begin, data_start + end)
        spans.append((begin, end, name))
    cursor = 0
    for begin, end, name in sorted(spans):
        if begin != cursor:
            kind = "overlaps" if begin < cursor else "leaves a gap before"
            raise ExportValidationError(f"{path.name}: tensor {name!r} {kind} byte {cursor} of the data region")
        cursor = end
    if data_start + cursor != file_size:
        raise ExportValidationError(
            f"{path.name}: data region ends at byte {data_start + cursor} but the file has {file_size} bytes "
            "(truncated or trailing data)"
        )
    return SafetensorsFile(path, metadata, tensors, data_start, file_size)


def _numpy_or_none() -> Any:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def count_nonfinite(
    path: Path, tensors: Iterable[TensorInfo], backend: str = "auto"
) -> tuple[dict[str, dict[str, int]], str]:
    """Count NaN/Inf values per floating-point tensor by exponent-bit tests.

    Returns ``({tensor: {"nan": n, "inf": m}}, backend)``; ``backend`` is ``numpy``, ``python`` or ``auto``."""
    numpy = None
    if backend in ("auto", "numpy"):
        numpy = _numpy_or_none()
        if numpy is None and backend == "numpy":
            raise ExportValidationError("--finite-scan numpy requested but numpy is not importable")
    used = "numpy" if numpy is not None else "python"
    result: dict[str, dict[str, int]] = {}
    targets = [tensor for tensor in tensors if tensor.dtype in _FLOAT_LAYOUTS and tensor.end > tensor.begin]
    if not targets:
        return result, used
    with Path(path).open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        for tensor in targets:
            layout = _FLOAT_LAYOUTS[tensor.dtype]
            nan = inf = 0
            step = _SCAN_CHUNK - _SCAN_CHUNK % layout.size
            position = tensor.begin
            while position < tensor.end:
                stop = min(tensor.end, position + step)
                chunk = mapped[position:stop]
                if numpy is not None:
                    values = numpy.frombuffer(chunk, dtype=layout.numpy_dtype)
                    exponent = (values & layout.exponent_mask) == layout.exponent_mask
                    if exponent.any():
                        mantissa = (values & layout.mantissa_mask) != 0
                        nan += int(numpy.count_nonzero(exponent & mantissa))
                        inf += int(numpy.count_nonzero(exponent & ~mantissa))
                else:
                    top = chunk[layout.size - 1 :: layout.size]
                    if layout.candidate_top_bytes.search(top) is not None:
                        for match in layout.candidate_top_bytes.finditer(top):
                            offset = match.start() * layout.size
                            value = int.from_bytes(chunk[offset : offset + layout.size], "little")
                            if value & layout.exponent_mask == layout.exponent_mask:
                                if value & layout.mantissa_mask:
                                    nan += 1
                                else:
                                    inf += 1
                position = stop
            if nan or inf:
                result[tensor.name] = {"nan": nan, "inf": inf}
    return result, used


# ── expected tensors ────────────────────────────────────────────────────────


def target_layer_ids(config: Mapping[str, Any], method: str) -> Any:
    """Target layer ids where vLLM reads them for ``method``."""
    if method == "dflash2":
        nested = config.get("dflash_config")
        return nested.get("target_layer_ids") if isinstance(nested, Mapping) else None
    return config.get("target_layer_ids")


def expected_tensor_shapes(config: Mapping[str, Any], method: str) -> dict[str, tuple[int, ...]]:
    """Exact serving tensor names and shapes implied by an export config.

    Raises :class:`ExportValidationError` when a field needed to derive a shape is missing or invalid."""

    def need(mapping: Mapping[str, Any], key: str, where: str = "config") -> int:
        value = mapping.get(key)
        if not _is_int(value) or value <= 0:
            raise ExportValidationError(f"{where}.{key} must be a positive integer to derive tensor shapes")
        return int(value)

    if method not in METHODS:
        raise ExportValidationError(f"unknown method {method!r}; expected one of {METHODS}")
    hidden = need(config, "hidden_size")
    intermediate = need(config, "intermediate_size")
    layers = need(config, "num_hidden_layers")
    heads = need(config, "num_attention_heads")
    kv_heads = need(config, "num_key_value_heads")
    head_dim = need(config, "head_dim")
    vocab = need(config, "vocab_size")
    taps = target_layer_ids(config, method)
    if not isinstance(taps, list) or not taps:
        raise ExportValidationError("target_layer_ids must be a non-empty list to derive the fc shape")
    target_hidden = config.get("target_hidden_size", hidden) if method == "dspark" else hidden
    if not _is_int(target_hidden) or target_hidden <= 0:
        raise ExportValidationError("config.target_hidden_size must be a positive integer")

    shapes: dict[str, tuple[int, ...]] = {
        "fc.weight": (hidden, len(taps) * int(target_hidden)),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
    }
    nested: Mapping[str, Any] = {}
    if method == "dflash2":
        raw_nested = config.get("dflash_config")
        if not isinstance(raw_nested, Mapping):
            raise ExportValidationError("DFlash2 config needs a dflash_config object")
        nested = raw_nested
    for index in range(layers):
        prefix = f"layers.{index}."
        shapes.update(
            {
                prefix + "self_attn.q_proj.weight": (heads * head_dim, hidden),
                prefix + "self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
                prefix + "self_attn.v_proj.weight": (kv_heads * head_dim, hidden),
                prefix + "self_attn.o_proj.weight": (hidden, heads * head_dim),
                prefix + "self_attn.q_norm.weight": (head_dim,),
                prefix + "self_attn.k_norm.weight": (head_dim,),
                prefix + "mlp.gate_proj.weight": (intermediate, hidden),
                prefix + "mlp.up_proj.weight": (intermediate, hidden),
                prefix + "mlp.down_proj.weight": (hidden, intermediate),
                prefix + "input_layernorm.weight": (hidden,),
                prefix + "post_attention_layernorm.weight": (hidden,),
            }
        )
        if method == "dflash2":
            kernel = need(nested, "conv_kernel_size", "dflash_config")
            group = need(nested, "conv_group_size", "dflash_config")
            if hidden % group:
                raise ExportValidationError(f"dflash_config.conv_group_size={group} must divide hidden_size={hidden}")
            for side in ("attention_conv", "mlp_conv"):
                shapes[f"{prefix}{side}.base_kernel"] = (2, kernel, hidden)
                shapes[f"{prefix}{side}.kernel_projection.weight"] = (2 * kernel * (hidden // group), hidden)
    if method == "dspark":
        draft_vocab = config.get("draft_vocab_size", vocab)
        if not _is_int(draft_vocab) or draft_vocab <= 0:
            raise ExportValidationError("config.draft_vocab_size must be a positive integer")
        shapes["embed_tokens.weight"] = (vocab, hidden)
        rank = need(config, "markov_rank")
        shapes["markov_head.markov_w1.weight"] = (vocab, rank)
        shapes["markov_head.markov_w2.weight"] = (int(draft_vocab), rank)
        if config.get("enable_confidence_head") is True:
            width = hidden + rank if config.get("confidence_head_with_markov") is True else hidden
            shapes["confidence_head.proj.weight"] = (1, width)
            shapes["confidence_head.proj.bias"] = (1,)
    else:
        rank = need(nested, "selector_rank", "dflash_config")
        shapes["candidate_selector.predecessor_codebook"] = (vocab, rank)
        shapes["candidate_selector.successor_codebook"] = (vocab, rank)
        shapes["candidate_selector.hidden_projection.weight"] = (rank, hidden)
    return shapes


# ── config rules ────────────────────────────────────────────────────────────

# Optional top-level keys and the values they may take. Anything not listed as
# required or optional fails the exact-field check.
_OPTIONAL_COMMON: dict[str, Any] = {
    "_torchspec_version": lambda value: value == TORCHSPEC_VERSION_TXT,
    "attention_bias": lambda value: value is False,
    "attention_dropout": lambda value: _is_number(value) and float(value) == 0.0,
    "hidden_act": lambda value: value == "silu",
    "initializer_range": _is_number,
    "use_cache": lambda value: isinstance(value, bool),
    "transformers_version": lambda value: isinstance(value, str),
    "dtype": lambda value: value == "bfloat16",
    "rope_scaling": lambda value: value is None,
    "rope_parameters": lambda value: isinstance(value, Mapping),
    "rope_theta": _is_number,
    "use_sliding_window": lambda value: value is False,
    "sliding_window": lambda value: value is None,
    "max_window_layers": _is_int,
    "fc_norm": lambda value: value is False,
    "bos_token_id": lambda value: value is None or _is_int(value),
    "eos_token_id": lambda value: (
        value is None or _is_int(value) or (isinstance(value, list) and all(map(_is_int, value)))
    ),
    "pad_token_id": lambda value: value is None or _is_int(value),
}
_REQUIRED_COMMON = (
    "architectures",
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "num_hidden_layers",
    "vocab_size",
    "draft_vocab_size",
    "rms_norm_eps",
    "max_position_embeddings",
    "num_target_layers",
    "tie_word_embeddings",
    "torch_dtype",
)
_REQUIRED_DSPARK = (
    "target_layer_ids",
    "mask_token_id",
    "markov_rank",
    "markov_head_type",
    "enable_confidence_head",
    "confidence_head_with_markov",
    "block_size",
    "sample_from_anchor",
)
_OPTIONAL_DSPARK: dict[str, Any] = {
    "target_num_hidden_layers": _is_int,
    "target_hidden_size": _is_int,
    "layer_types": lambda value: isinstance(value, list),
    "is_causal": lambda value: value is False,
}
_REQUIRED_DFLASH2 = ("is_causal", "layer_types", "dflash_config")
_REQUIRED_DFLASH2_NESTED = (
    "block_size",
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
    "target_layer_ids",
    "mask_token_id",
)
_OPTIONAL_DFLASH2_NESTED: dict[str, Any] = {
    "input_embedding_scale": lambda value: _is_number(value) and float(value) == 1.0,
    "output_multiplier": lambda value: _is_number(value) and float(value) == 1.0,
    "final_logit_softcapping": lambda value: value is None,
    "attention_mode": lambda value: value == "gqa",
}


def _rope_theta(config: Mapping[str, Any]) -> tuple[float | None, str]:
    params = config.get("rope_parameters")
    nested = params.get("rope_theta") if isinstance(params, Mapping) else None
    top = config.get("rope_theta")
    if nested is not None and top is not None and not _close(top, float(nested)):
        return None, f"rope_theta={top} disagrees with rope_parameters.rope_theta={nested}"
    if isinstance(params, Mapping) and params.get("rope_type", "default") != "default":
        return None, f"rope_parameters.rope_type must be 'default', got {params.get('rope_type')!r}"
    if isinstance(params, Mapping) and set(params) - {"rope_theta", "rope_type"}:
        return None, f"rope_parameters has unsupported keys {sorted(set(params) - {'rope_theta', 'rope_type'})}"
    value = nested if nested is not None else top
    if not _is_number(value):
        return None, "rope_theta is missing (TorchSpec silently trains with 10000 when it is absent)"
    return float(value), ""


def _check_layer_types(report: _Report, config: Mapping[str, Any], layers: Any, *, required: bool) -> None:
    layer_types = config.get("layer_types")
    if layer_types is None and not required:
        return
    ok = (
        isinstance(layer_types, list)
        and _is_int(layers)
        and len(layer_types) == layers
        and all(kind == "full_attention" for kind in layer_types)
    )
    report.add("config.layer_types", ok, f"must be {layers} x 'full_attention' (the recipe), got {layer_types!r}")


def check_config(
    config: Mapping[str, Any],
    method: str,
    *,
    profile: str = "qwen3-4b",
    max_model_len: int = SERVING_MAX_MODEL_LEN,
    report: _Report | None = None,
) -> list[Check]:
    """Apply the exact serving-config rules for ``method``; returns the checks."""
    report = report or _Report()
    start = len(report.checks)
    if method not in METHODS:
        report.add("config.method", False, f"unknown method {method!r}")
        return report.checks[start:]
    nested_raw = config.get("dflash_config")
    nested: Mapping[str, Any] = nested_raw if isinstance(nested_raw, Mapping) else {}

    # Exact top-level field set.
    required = list(_REQUIRED_COMMON) + list(_REQUIRED_DSPARK if method == "dspark" else _REQUIRED_DFLASH2)
    optional = dict(_OPTIONAL_COMMON)
    if method == "dspark":
        optional.update(_OPTIONAL_DSPARK)
    missing = [key for key in required if key not in config]
    report.add("config.required_fields", not missing, f"missing {missing}" if missing else "", missing or None)
    unknown = sorted(set(config) - set(required) - set(optional))
    report.add(
        "config.exact_fields",
        not unknown,
        f"unexpected top-level keys {unknown}; the serving config must carry exactly the {method} field set"
        if unknown
        else "",
        unknown or None,
    )
    bad_optional = sorted(key for key, rule in optional.items() if key in config and not rule(config[key]))
    report.add(
        "config.optional_values",
        not bad_optional,
        f"keys with disallowed values: {[(key, config[key]) for key in bad_optional]}" if bad_optional else "",
    )

    # Keys that silently change vLLM behaviour.
    anchor_paths = find_key_paths(config, "sample_from_anchor")
    if method == "dspark":
        nested_anchor = [path for path in anchor_paths if path != "$.sample_from_anchor"]
        report.add(
            "config.sample_from_anchor",
            config.get("sample_from_anchor") is True and not nested_anchor,
            "DSpark needs top-level sample_from_anchor=true and none nested "
            f"(vLLM DFlashSpeculator raises on a nested one); found {anchor_paths}",
        )
        report.add(
            "config.no_dflash_config",
            "dflash_config" not in config,
            "DSpark exports must not carry a nested dflash_config (vLLM reads its target_layer_ids first)",
        )
    else:
        report.add(
            "config.sample_from_anchor",
            not anchor_paths,
            f"DFlash2 must not carry sample_from_anchor anywhere; found {anchor_paths}",
        )
    overrides = [path for key in LAYER_ID_OVERRIDE_KEYS for path in find_key_paths(config, key)]
    report.add(
        "config.layer_id_overrides",
        not overrides,
        f"layer-id override keys change vLLM's tap resolution and are forbidden: {overrides}",
    )
    fc_norm_paths = [path for path in find_key_paths(config, "fc_norm") if path != "$.fc_norm"]
    report.add(
        "config.fc_norm", not fc_norm_paths and config.get("fc_norm", False) is False, "fc_norm must be absent/false"
    )

    # Architecture and serving identity.
    report.add(
        "config.architectures",
        config.get("architectures") == [ARCHITECTURE[method]],
        f"expected [{ARCHITECTURE[method]!r}], got {config.get('architectures')!r}",
    )
    report.add(
        "config.model_type", config.get("model_type") == "qwen3", f"expected 'qwen3', got {config.get('model_type')!r}"
    )
    report.add("config.torch_dtype", config.get("torch_dtype") == "bfloat16", f"got {config.get('torch_dtype')!r}")
    report.add(
        "config.tie_word_embeddings",
        config.get("tie_word_embeddings") is False,
        "drafts share the target embedding/lm_head at load time; tie_word_embeddings must be false",
    )

    hidden = config.get("hidden_size")
    vocab = config.get("vocab_size")
    layers = config.get("num_hidden_layers")
    report.add(
        "config.draft_vocab_size",
        _is_int(vocab) and config.get("draft_vocab_size") == vocab,
        f"full vocabulary required (no pruning): draft_vocab_size={config.get('draft_vocab_size')!r} "
        f"vocab_size={vocab!r}",
    )
    head_dim = config.get("head_dim")
    report.add(
        "config.head_dim",
        _is_int(head_dim) and head_dim > 0,
        "head_dim must be explicit (TorchSpec otherwise trains hidden/heads, vLLM loads 128)",
    )
    theta, theta_error = _rope_theta(config)
    report.add("config.rope_theta", theta is not None, theta_error)
    max_pos = config.get("max_position_embeddings")
    report.add(
        "config.max_position_embeddings",
        _is_int(max_pos) and max_pos >= max_model_len,
        f"max_position_embeddings={max_pos!r} must be >= serving max_model_len={max_model_len} "
        "(vLLM does not fix it up)",
    )

    # Target layers and mask token, where vLLM reads them.
    taps = target_layer_ids(config, method)
    depth = config.get("num_target_layers")
    taps_ok = (
        isinstance(taps, list)
        and bool(taps)
        and all(_is_int(tap) for tap in taps)
        and all(a < b for a, b in zip(taps, taps[1:], strict=False))
        and taps[0] >= 0
        and _is_int(depth)
        and taps[-1] < depth
    )
    report.add(
        "config.target_layer_ids",
        taps_ok,
        f"target_layer_ids must be strictly increasing and < num_target_layers (target depth {depth!r}); got {taps!r}",
    )
    if method == "dspark":
        target_depth = config.get("target_num_hidden_layers")
        if target_depth is not None:
            report.add(
                "config.num_target_layers",
                target_depth == depth,
                f"serving num_target_layers ({depth!r}) must be the target depth "
                f"(target_num_hidden_layers={target_depth!r})",
            )
        if "target_hidden_size" in config:
            report.add(
                "config.target_hidden_size",
                config.get("target_hidden_size") == hidden,
                f"target_hidden_size={config.get('target_hidden_size')!r} must equal hidden_size={hidden!r}",
            )
    mask = config.get("mask_token_id") if method == "dspark" else nested.get("mask_token_id")
    report.add(
        "config.mask_token_id",
        _is_int(mask) and _is_int(vocab) and 0 <= mask < vocab,
        f"mask_token_id={mask!r} must be inside the vocabulary ({vocab!r})",
    )

    # Method-specific block/head semantics.
    if method == "dspark":
        report.add(
            "config.block_size",
            config.get("block_size") == DSPARK_BLOCK_SIZE,
            f"DSpark block_size must be {DSPARK_BLOCK_SIZE} (== training dflash_block_size == serving K), "
            f"got {config.get('block_size')!r}",
        )
        report.add(
            "config.markov_rank",
            _is_int(config.get("markov_rank")) and config["markov_rank"] > 0,
            "markov_rank must be explicit (vLLM has no default)",
        )
        report.add(
            "config.markov_head_type",
            config.get("markov_head_type") == "vanilla",
            f"got {config.get('markov_head_type')!r}",
        )
        for key in ("enable_confidence_head", "confidence_head_with_markov"):
            report.add(
                f"config.{key}", config.get(key) is True, f"{key} must be explicitly true (vLLM defaults to false)"
            )
        _check_layer_types(report, config, layers, required=False)
    else:
        missing_nested = [key for key in _REQUIRED_DFLASH2_NESTED if key not in nested]
        unknown_nested = sorted(set(nested) - set(_REQUIRED_DFLASH2_NESTED) - set(_OPTIONAL_DFLASH2_NESTED))
        bad_nested = sorted(
            key for key, rule in _OPTIONAL_DFLASH2_NESTED.items() if key in nested and not rule(nested[key])
        )
        report.add(
            "config.dflash_config_fields",
            isinstance(nested_raw, Mapping) and not missing_nested and not unknown_nested and not bad_nested,
            f"dflash_config missing {missing_nested}, unexpected {unknown_nested}, bad values {bad_nested}",
        )
        leftovers = sorted(
            key
            for key in (
                *_REQUIRED_DFLASH2_NESTED,
                *_OPTIONAL_DFLASH2_NESTED,
                "target_hidden_size",
                "target_num_hidden_layers",
                "markov_rank",
            )
            if key in config
        )
        report.add(
            "config.dflash2_no_top_level_leftovers",
            not leftovers,
            f"keys that dflash2_config_for_serving moves/pops are still top-level: {leftovers}",
        )
        report.add(
            "config.block_size",
            nested.get("block_size") == DFLASH2_BLOCK_SIZE,
            f"DFlash2 dflash_config.block_size must be {DFLASH2_BLOCK_SIZE} (serve with K=block_size-1="
            f"{NUM_SPECULATIVE_TOKENS}), got {nested.get('block_size')!r}",
        )
        kernel, group = nested.get("conv_kernel_size"), nested.get("conv_group_size")
        report.add(
            "config.conv",
            _is_int(kernel)
            and _is_int(group)
            and 1 <= kernel <= DFLASH2_BLOCK_SIZE
            and group > 0
            and _is_int(hidden)
            and hidden % group == 0,
            f"conv_kernel_size={kernel!r} must be in [1, block] and conv_group_size={group!r} must divide hidden",
        )
        top_k = nested.get("selector_top_k")
        report.add(
            "config.selector",
            _is_int(nested.get("selector_rank"))
            and nested["selector_rank"] > 0
            and _is_int(top_k)
            and _is_int(vocab)
            and 2 <= top_k <= vocab,
            f"selector_rank={nested.get('selector_rank')!r} selector_top_k={top_k!r}",
        )
        report.add("config.is_causal", config.get("is_causal") is False, "DFlash2 draft attention is non-causal")
        _check_layer_types(report, config, layers, required=True)

    recipe = PROFILE_RECIPES.get(profile)
    check_name = f"config.{profile.replace('-', '_')}_profile"
    if recipe is not None and method not in recipe.heads:
        report.add(check_name, False, f"{method} is not planned for the {recipe.label} recipe")
    elif recipe is not None:
        geometry = dict(recipe.geometry)
        wrong: list[tuple[str, Any, Any]] = []
        for key, expected in geometry.items():
            actual = taps if key == "target_layer_ids" else (mask if key == "mask_token_id" else config.get(key))
            if key == "rope_theta":
                actual = theta
            if isinstance(expected, float):
                if not _close(actual, expected):
                    wrong.append((key, actual, expected))
            elif actual != expected:
                wrong.append((key, actual, expected))
        heads = recipe.heads[method]
        source = config if method == "dspark" else nested
        wrong.extend((key, source.get(key), value) for key, value in heads.items() if source.get(key) != value)
        report.add(
            check_name,
            not wrong,
            f"values differ from the {recipe.label} recipe: "
            + ", ".join(f"{k}={a!r} (expected {e!r})" for k, a, e in wrong)
            if wrong
            else "",
        )
    elif profile != "generic":
        report.add("config.profile", False, f"unknown profile {profile!r}; expected one of {PROFILES}")
    return report.checks[start:]


# ── directory / weights ─────────────────────────────────────────────────────


def _weight_files(export_dir: Path, report: _Report) -> list[Path]:
    """Return the weight files after checking the directory holds nothing else."""
    entries = sorted(export_dir.iterdir(), key=lambda item: item.name)
    subdirs = [entry.name for entry in entries if entry.is_dir()]
    names = {entry.name for entry in entries if not entry.is_dir()}
    shards = sorted(name for name in names if _SHARD_RE.match(name))
    allowed = {CONFIG_FILE, MANIFEST_FILE, CONVERT_LOG_FILE}
    weights: list[Path] = []
    if SINGLE_WEIGHTS_FILE in names:
        allowed.add(SINGLE_WEIGHTS_FILE)
        weights = [export_dir / SINGLE_WEIGHTS_FILE]
        report.add(
            "files.layout",
            not shards and INDEX_FILE not in names,
            "single-file export must not also contain shards or a shard index (stale files)",
        )
    elif INDEX_FILE in names:
        allowed.add(INDEX_FILE)
        index = _load_json(export_dir / INDEX_FILE, "shard index")
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if not isinstance(weight_map, Mapping) or not weight_map:
            report.add("files.index", False, "model.safetensors.index.json has no weight_map")
        else:
            referenced = sorted(set(weight_map.values()))
            totals = {match.group(2) for name in referenced if (match := _SHARD_RE.match(str(name)))}
            ok = (
                all(_SHARD_RE.match(str(name)) for name in referenced)
                and len(totals) == 1
                and len(referenced) == int(next(iter(totals)))
                and set(referenced) == set(shards)
            )
            report.add(
                "files.index",
                ok,
                f"index references {referenced} but the directory has shards {shards}",
            )
            allowed.update(shards)
            weights = [export_dir / name for name in shards]
    else:
        report.add("files.weights_present", False, f"no {SINGLE_WEIGHTS_FILE} or {INDEX_FILE} in {export_dir}")
    report.add("files.config_present", CONFIG_FILE in names, f"{CONFIG_FILE} missing")
    stray = sorted(names - allowed)
    report.add(
        "files.no_stray_files",
        not stray and not subdirs,
        f"unexpected files {stray} / directories {subdirs}; exports must be written into a fresh empty directory",
        (stray + [f"{name}/" for name in subdirs]) or None,
    )
    return weights


def _check_manifest(
    export_dir: Path,
    method: str,
    options: ValidationOptions,
    file_hashes: Mapping[str, str],
    report: _Report,
) -> None:
    path = export_dir / MANIFEST_FILE
    if not path.exists():
        report.add("manifest.present", not options.require_manifest, f"{MANIFEST_FILE} missing")
        return
    manifest = _load_json(path, "export manifest")
    if not isinstance(manifest, Mapping) or manifest.get("schema") != MANIFEST_SCHEMA:
        report.add("manifest.schema", False, f"expected schema {MANIFEST_SCHEMA!r}")
        return
    report.add("manifest.method", manifest.get("method") == method, f"manifest method {manifest.get('method')!r}")
    files = manifest.get("files")
    mismatched: list[str] = []
    if not isinstance(files, Mapping) or not files:
        report.add("manifest.files", False, "manifest has no file hashes")
        return
    for name, entry in sorted(files.items()):
        expected = entry.get("sha256") if isinstance(entry, Mapping) else None
        if file_hashes.get(name) != expected:
            mismatched.append(name)
    unlisted = sorted(set(file_hashes) - set(files) - {MANIFEST_FILE})
    report.add("manifest.covers_files", not unlisted, f"files not recorded in the manifest: {unlisted}")
    report.add("manifest.file_hashes", not mismatched, f"files changed since export: {mismatched}", mismatched or None)
    hashed = {name: entry["sha256"] for name, entry in files.items() if name not in (CONVERT_LOG_FILE, MANIFEST_FILE)}
    digest = content_digest(hashed) if hashed else ""
    report.add(
        "manifest.content_sha256",
        digest == manifest.get("content_sha256"),
        f"manifest content_sha256 {manifest.get('content_sha256')!r} != recomputed {digest!r}",
    )
    if options.expect_content_address:
        report.add(
            "manifest.content_address",
            bool(digest) and digest.startswith(export_dir.name) and len(export_dir.name) >= 16,
            f"directory name {export_dir.name!r} is not the content address {digest[:16]!r}",
        )
    if options.expected_torchspec_commit:
        commit = (manifest.get("torchspec") or {}).get("commit")
        report.add(
            "manifest.torchspec_commit",
            commit == options.expected_torchspec_commit,
            f"exported with TorchSpec {commit!r}, expected {options.expected_torchspec_commit!r}",
        )


_EXTRACTED_RE = re.compile(r"Extracted (\d+) model weight keys")


def check_convert_log(
    text: str, method: str, exported_tensors: int | None, report: _Report | None = None
) -> list[Check]:
    """Reject converter logs that report key mismatches or did not finish."""
    report = report or _Report()
    start = len(report.checks)
    mismatch_lines = [
        line.strip() for line in text.splitlines() if "Missing keys:" in line or "Unexpected keys:" in line
    ]
    report.add(
        "convert_log.no_key_mismatch",
        not mismatch_lines,
        "converter reported missing/unexpected keys (missing tensors are exported with random init): "
        + " | ".join(line[:300] for line in mismatch_lines),
    )
    report.add("convert_log.no_traceback", "Traceback (most recent call last)" not in text, "converter raised")
    report.add("convert_log.completed", "Model saved to" in text, "converter log lacks 'Model saved to'")
    found = [int(value) for value in _EXTRACTED_RE.findall(text)]
    if exported_tensors is not None:
        # DFlash2 serving drops the frozen embed_tokens that the checkpoint carries.
        allowed = {exported_tensors} if method == "dspark" else {exported_tensors, exported_tensors + 1}
        report.add(
            "convert_log.extracted_keys",
            len(found) == 1 and found[0] in allowed,
            f"'Extracted N model weight keys' reported {found}, expected one of {sorted(allowed)}",
        )
    return report.checks[start:]


def _tensor_bytes_equal(left: Path, left_info: TensorInfo, right: Path, right_info: TensorInfo) -> bool:
    if left_info.dtype != right_info.dtype or left_info.shape != right_info.shape:
        return False
    with left.open("rb") as a, right.open("rb") as b:
        a.seek(left_info.begin)
        b.seek(right_info.begin)
        remaining = left_info.end - left_info.begin
        while remaining:
            size = min(remaining, 16 * 1024 * 1024)
            if a.read(size) != b.read(size):
                return False
            remaining -= size
    return True


def _find_target_tensor(target_dir: Path, key: str) -> tuple[Path, TensorInfo] | None:
    index_path = target_dir / INDEX_FILE
    candidates: list[Path] = []
    if index_path.is_file():
        index = _load_json(index_path, "target index")
        shard = (index.get("weight_map") or {}).get(key) if isinstance(index, Mapping) else None
        if shard:
            candidates.append(target_dir / str(shard))
    elif (target_dir / SINGLE_WEIGHTS_FILE).is_file():
        candidates.append(target_dir / SINGLE_WEIGHTS_FILE)
    for candidate in candidates:
        header = read_safetensors_header(candidate)
        if key in header.tensors:
            return candidate, header.tensors[key]
    return None


def _check_target(
    config: Mapping[str, Any],
    method: str,
    options: ValidationOptions,
    tensors: Mapping[str, tuple[Path, TensorInfo]],
    report: _Report,
) -> None:
    assert options.target_model_path is not None
    target_dir = Path(options.target_model_path)
    target = _load_json(target_dir / CONFIG_FILE, "target config")
    # Multimodal wrappers (e.g. Qwen3.5) keep the language model's geometry under text_config.
    text = target.get("text_config")
    if isinstance(text, Mapping):
        target = text
    taps = target_layer_ids(config, method)
    depth = target.get("num_hidden_layers")
    mismatches = []
    for draft_key, target_key in (("hidden_size", "hidden_size"), ("vocab_size", "vocab_size")):
        if config.get(draft_key) != target.get(target_key):
            mismatches.append(f"{draft_key}={config.get(draft_key)!r} vs target {target.get(target_key)!r}")
    if config.get("num_target_layers") != depth:
        mismatches.append(f"num_target_layers={config.get('num_target_layers')!r} vs target depth {depth!r}")
    if isinstance(taps, list) and taps and _is_int(depth) and max(taps) >= depth:
        mismatches.append(f"target_layer_ids {taps} exceed target depth {depth}")
    report.add("target.geometry", not mismatches, "; ".join(mismatches))
    if method == "dspark" and "embed_tokens.weight" in tensors:
        located = _find_target_tensor(target_dir, options.embedding_key)
        if located is None:
            report.add("target.embedding", False, f"target has no {options.embedding_key!r}")
        else:
            path, info = tensors["embed_tokens.weight"]
            report.add(
                "target.embedding",
                _tensor_bytes_equal(path, info, located[0], located[1]),
                "exported embed_tokens must be bitwise equal to the target embedding "
                "(export with --target-model-path so vLLM shares it)",
            )


def _check_training_config(config: Mapping[str, Any], method: str, options: ValidationOptions, report: _Report) -> None:
    assert options.training_draft_config is not None
    raw = _load_json(Path(options.training_draft_config), "training draft config")
    if not isinstance(raw, Mapping):
        report.add("training_config.consistent", False, "training draft config is not a JSON object")
        return
    raw_nested_value, nested_value = raw.get("dflash_config"), config.get("dflash_config")
    raw_nested: Mapping[str, Any] = raw_nested_value if isinstance(raw_nested_value, Mapping) else {}
    nested: Mapping[str, Any] = nested_value if isinstance(nested_value, Mapping) else {}
    keys = [
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_hidden_layers",
        "vocab_size",
        "rms_norm_eps",
        "rope_theta",
        "max_position_embeddings",
    ]
    if method == "dspark":
        keys += ["target_layer_ids", "mask_token_id", "markov_rank", "markov_head_type"]
        keys += ["enable_confidence_head", "confidence_head_with_markov"]
    diffs = [
        f"{key}: export {config.get(key)!r} vs training {raw.get(key)!r}"
        for key in keys
        if raw.get(key) != config.get(key)
    ]
    if method == "dspark" and "block_size" in raw and raw["block_size"] != config.get("block_size"):
        diffs.append(f"block_size: export {config.get('block_size')!r} vs training {raw['block_size']!r}")
    if method == "dflash2":
        for key in _REQUIRED_DFLASH2_NESTED:
            trained = raw_nested.get(key, raw.get(key))
            if trained != nested.get(key):
                diffs.append(f"dflash_config.{key}: export {nested.get(key)!r} vs training {trained!r}")
    report.add("training_config.consistent", not diffs, "; ".join(diffs))


def validate_export(export_dir: Path | str, options: ValidationOptions) -> dict[str, Any]:
    """Validate one export directory; returns the JSON-serialisable report."""
    export_dir = Path(export_dir)
    report = _Report()
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "method": options.method,
        "profile": options.profile,
        "export_dir": str(export_dir),
        "max_model_len": options.max_model_len,
        "serving": {
            "vllm_method": VLLM_METHOD.get(options.method),
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
    }
    try:
        if options.method not in METHODS:
            raise ExportValidationError(f"unknown method {options.method!r}; expected one of {METHODS}")
        if not export_dir.is_dir():
            raise ExportValidationError(f"export directory {export_dir} does not exist")
        weight_files = _weight_files(export_dir, report)
        file_hashes = {
            path.name: sha256_file(path)
            for path in sorted(export_dir.iterdir(), key=lambda p: p.name)
            if path.is_file()
        }
        summary["files"] = file_hashes
        config_path = export_dir / CONFIG_FILE
        config: Mapping[str, Any] = {}
        if config_path.is_file():
            loaded = _load_json(config_path, "export config")
            if not isinstance(loaded, Mapping):
                raise ExportValidationError("config.json is not a JSON object")
            config = loaded
            check_config(
                config, options.method, profile=options.profile, max_model_len=options.max_model_len, report=report
            )
        tensors: dict[str, tuple[Path, TensorInfo]] = {}
        headers: list[SafetensorsFile] = []
        duplicates: list[str] = []
        for weight_file in weight_files:
            header = read_safetensors_header(weight_file)
            headers.append(header)
            for name, info in header.tensors.items():
                if name in tensors:
                    duplicates.append(name)
                tensors[name] = (weight_file, info)
        if weight_files:
            report.add("tensors.no_duplicates", not duplicates, f"tensors stored twice: {duplicates}")
            index_path = export_dir / INDEX_FILE
            if index_path.is_file():
                weight_map = _load_json(index_path, "shard index").get("weight_map", {})
                wrong_home = sorted(name for name, (path, _) in tensors.items() if weight_map.get(name) != path.name)
                extra = sorted(set(weight_map) - set(tensors))
                report.add("files.index_matches_shards", not wrong_home and not extra, f"{wrong_home} / {extra}")
            metadata_ok = all(
                header.metadata is None
                or header.metadata.get("torchspec_version", TORCHSPEC_VERSION_TXT) == TORCHSPEC_VERSION_TXT
                for header in headers
            )
            report.add("tensors.metadata", metadata_ok, "safetensors __metadata__.torchspec_version mismatch")

        expected: dict[str, tuple[int, ...]] = {}
        if config:
            try:
                expected = expected_tensor_shapes(config, options.method)
            except ExportValidationError as exc:
                report.add("tensors.expected_shapes", False, str(exc))
        if expected and weight_files:
            actual = set(tensors)
            missing = sorted(set(expected) - actual)
            unexpected = sorted(actual - set(expected))
            hints = []
            if any(name.startswith("lm_head") for name in unexpected):
                hints.append("lm_head must not be exported (shared from the target)")
            if any(name in ("d2t", "t2d") for name in unexpected):
                hints.append("vocab-pruning maps d2t/t2d are forbidden (full vocabulary only)")
            if any(name.startswith(_INTERNAL_PREFIXES) for name in unexpected):
                hints.append("internal TorchSpec names leaked (context_proj/context_norm/final_norm/midlayer)")
            if any(name.startswith("fc_norm") for name in unexpected):
                hints.append("fc_norm.* has no vLLM parameter")
            if any(name.endswith("_codebook.weight") for name in unexpected):
                hints.append("DFlash2 selector codebooks carry no '.weight' suffix")
            report.add(
                "tensors.missing",
                not missing,
                f"missing tensors {missing} (vLLM would serve uninitialised memory for them)",
                missing or None,
            )
            report.add(
                "tensors.unexpected",
                not unexpected,
                f"unexpected tensors {unexpected}" + (f" ({'; '.join(hints)})" if hints else ""),
                unexpected or None,
            )
            wrong_shapes = {
                name: {"expected": list(shape), "actual": list(tensors[name][1].shape)}
                for name, shape in expected.items()
                if name in tensors and tensors[name][1].shape != shape
            }
            report.add("tensors.shapes", not wrong_shapes, f"shape mismatches {wrong_shapes}", wrong_shapes or None)
            parameter_count = sum(info.numel for _, info in tensors.values())
            summary["tensor_count"] = len(tensors)
            summary["parameter_count"] = parameter_count
            recipe = PROFILE_RECIPES.get(options.profile)
            if recipe is not None and options.method in recipe.tensor_count:
                report.add(
                    f"tensors.{options.profile.replace('-', '_')}_counts",
                    len(tensors) == recipe.tensor_count[options.method]
                    and parameter_count == recipe.parameter_count[options.method],
                    f"{len(tensors)} tensors / {parameter_count} params, expected "
                    f"{recipe.tensor_count[options.method]} / {recipe.parameter_count[options.method]}",
                )
        if weight_files:
            non_bf16 = sorted(name for name, (_, info) in tensors.items() if info.dtype != "BF16")
            report.add("tensors.dtype_bf16", not non_bf16, f"non-BF16 tensors {non_bf16}", non_bf16 or None)
            nonfinite: dict[str, dict[str, int]] = {}
            backend = "python"
            for header in headers:
                found, backend = count_nonfinite(header.path, header.tensors.values(), options.finite_scan)
                nonfinite.update(found)
            summary["finite_scan_backend"] = backend
            report.add("tensors.finite", not nonfinite, f"NaN/Inf found in {sorted(nonfinite)}", nonfinite or None)

        _check_manifest(export_dir, options.method, options, file_hashes, report)
        log_path = options.convert_log or (export_dir / CONVERT_LOG_FILE)
        if Path(log_path).is_file():
            text = Path(log_path).read_text(encoding="utf-8", errors="replace")
            check_convert_log(text, options.method, len(tensors) if weight_files else None, report)
        else:
            report.add(
                "convert_log.present",
                not options.require_convert_log,
                f"converter log {log_path} missing (re-export with export_draft.py or pass --convert-log)",
            )
        if config and options.target_model_path is not None:
            _check_target(config, options.method, options, tensors, report)
        if config and options.training_draft_config is not None:
            _check_training_config(config, options.method, options, report)
        if options.aux_layers is not None and config:
            taps = target_layer_ids(config, options.method)
            report.add(
                "training.aux_layers",
                list(options.aux_layers) == taps,
                f"inference.aux_hidden_states_layers {list(options.aux_layers)} != exported taps {taps}",
            )
    except ExportValidationError as exc:
        report.add("export.parse", False, str(exc))
    failures = report.failures
    summary.update(
        {
            "status": "pass" if not failures else "fail",
            "failures": [f"{check.name}: {check.detail}" for check in failures],
            "warnings": [f"{check.name}: {check.detail}" for check in report.warnings],
            "checks": [check.to_json() for check in report.checks],
        }
    )
    return summary


def _parse_layers(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in text.replace(" ", "").split(",") if item)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-dir", required=True, type=Path, help="export directory to validate")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--profile", default="qwen3-4b", choices=PROFILES, help="geometry profile (default qwen3-4b)")
    parser.add_argument("--max-model-len", type=int, default=SERVING_MAX_MODEL_LEN, help="serving max_model_len")
    parser.add_argument("--target-model-path", type=Path, help="target dir: cross-check geometry and DSpark embedding")
    parser.add_argument("--training-draft-config", type=Path, help="exact draft JSON used for training")
    parser.add_argument("--aux-layers", type=_parse_layers, help="training inference.aux_hidden_states_layers")
    parser.add_argument("--convert-log", type=Path, help=f"converter log (default <export-dir>/{CONVERT_LOG_FILE})")
    parser.add_argument("--no-require-convert-log", dest="require_convert_log", action="store_false")
    parser.add_argument("--require-manifest", action="store_true", help=f"fail when {MANIFEST_FILE} is absent")
    parser.add_argument(
        "--expect-content-address", action="store_true", help="directory name must be the manifest content address"
    )
    parser.add_argument("--expected-torchspec-commit", default=None, help="TorchSpec SHA the manifest must record")
    parser.add_argument("--finite-scan", choices=("auto", "numpy", "python"), default="auto")
    parser.add_argument("--embedding-key", default="model.embed_tokens.weight", help="target embedding tensor name")
    parser.add_argument("--report-out", type=Path, help="also write the JSON report here")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    embedding_key = args.embedding_key if args.embedding_key.endswith(".weight") else args.embedding_key + ".weight"
    options = ValidationOptions(
        method=args.method,
        profile=args.profile,
        max_model_len=args.max_model_len,
        target_model_path=args.target_model_path,
        training_draft_config=args.training_draft_config,
        aux_layers=args.aux_layers,
        convert_log=args.convert_log,
        require_convert_log=args.require_convert_log,
        require_manifest=args.require_manifest,
        expect_content_address=args.expect_content_address,
        expected_torchspec_commit=args.expected_torchspec_commit,
        finite_scan=args.finite_scan,
        embedding_key=embedding_key,
    )
    report = validate_export(args.export_dir, options)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    for line in report["failures"]:
        logger.error(f"[validate_export] FAIL {line}")
    (logger.info if report["status"] == "pass" else logger.error)(
        f"[validate_export] {report['status'].upper()} {args.export_dir}"
    )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
