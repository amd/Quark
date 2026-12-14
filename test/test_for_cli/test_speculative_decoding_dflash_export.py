#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU-only contract tests for the DFlash-family export, gate-suite and benchmark scripts.

Uses stdlib fixtures; tests needing external artifacts read them from ``QSD_*`` environment variables
(``QSD_DEEPSPEC_EVAL_DIR``, ``QSD_GSM8K_JSONL``, ``QSD_TORCHSPEC_DIR``) and skip otherwise."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import random
import struct
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "experimental"
    / "speculative_decoding"
    / "dflash_family"
    / "common"
    / "scripts"
)


def _load(name: str) -> ModuleType:
    # Same module names the scripts use for their sibling imports, so one instance is shared.
    module_name = f"qsd_dflash_family_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep __pycache__ out of the packaged assets tree
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


validate_export = _load("validate_export")
export_draft = _load("export_draft")
gate_suite = _load("gate_suite")
bench_spec = _load("bench_spec")
gsm8k_eval = _load("gsm8k_eval")

TORCHSPEC_COMMIT = "076a738fdd7e64be1495338f055e8188784633c4"

# ── fixtures: synthetic safetensors and exports ─────────────────────────────

_BF16_SMALL = 0x3C23  # ~0.00995, finite


def bf16_payload(numel: int, specials: Mapping[int, int] | None = None) -> bytes:
    data = bytearray(struct.pack("<H", _BF16_SMALL) * numel)
    for index, value in (specials or {}).items():
        struct.pack_into("<H", data, 2 * index, value)
    return bytes(data)


def write_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, Sequence[int]]],
    *,
    payloads: Mapping[str, bytes] | None = None,
    metadata: Mapping[str, str] | None = None,
    sparse: bool = False,
) -> None:
    """Write a safetensors file with the stdlib (header JSON + raw little-endian bytes)."""
    sizes = {"BF16": 2, "F16": 2, "F32": 4}
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        size = sizes[dtype] * math.prod(shape)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        if sparse:
            handle.truncate(8 + len(raw) + offset)
            return
        for name, (dtype, shape) in tensors.items():
            numel = math.prod(shape)
            data = (payloads or {}).get(name)
            if data is None:
                data = bf16_payload(numel) if dtype != "F32" else struct.pack("<f", 0.01) * numel
            handle.write(data)


def tiny_serving_config(method: str) -> dict[str, Any]:
    common = {
        "_torchspec_version": "0.1.0",
        "draft_vocab_size": 64,
        "head_dim": 8,
        "hidden_size": 32,
        "intermediate_size": 48,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 64,
        "layer_types": ["full_attention", "full_attention"],
        "num_target_layers": 6,
    }
    if method == "dspark":
        return {
            **common,
            "architectures": ["Qwen3DSparkModel"],
            "block_size": 7,
            "confidence_head_with_markov": True,
            "enable_confidence_head": True,
            "markov_head_type": "vanilla",
            "markov_rank": 4,
            "mask_token_id": 60,
            "sample_from_anchor": True,
            "target_hidden_size": 32,
            "target_layer_ids": [1, 3, 4],
            "target_num_hidden_layers": 6,
        }
    return {
        **common,
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 8,
            "conv_kernel_size": 2,
            "mask_token_id": 60,
            "selector_rank": 4,
            "selector_top_k": 4,
            "target_layer_ids": [1, 3, 4],
        },
        "is_causal": False,
    }


def qwen3_4b_serving_config(method: str) -> dict[str, Any]:
    """What TorchSpec 076a738 + export_draft normalization write for the DESIGN section-6 JSONs."""
    common = {
        "_torchspec_version": "0.1.0",
        "draft_vocab_size": 151936,
        "head_dim": 128,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "max_position_embeddings": 40960,
        "model_type": "qwen3",
        "num_attention_heads": 32,
        "num_hidden_layers": 5,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": 151936,
        "layer_types": ["full_attention"] * 5,
        "num_target_layers": 36,
    }
    if method == "dspark":
        return {
            **common,
            "architectures": ["Qwen3DSparkModel"],
            "block_size": 7,
            "confidence_head_with_markov": True,
            "enable_confidence_head": True,
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 151669,
            "sample_from_anchor": True,
            "target_hidden_size": 2560,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "target_num_hidden_layers": 36,
        }
    return {
        **common,
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 151669,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [1, 9, 17, 25, 33],
        },
        "is_causal": False,
    }


def convert_log(method: str, exported: int) -> str:
    extracted = exported if method == "dspark" else exported + 1
    kind = "native" if method == "dspark" else "serving"
    return (
        "[2026-10-14 10:00:00] INFO Loading FSDP model from /ckpt/iter_0000011/model\n"
        f"[2026-10-14 10:00:01] INFO Extracted {extracted} model weight keys (skipped 0 non-draft keys)\n"
        f"[2026-10-14 10:00:02] INFO Exporting {kind} checkpoint keys\n"
        "[2026-10-14 10:00:03] INFO Model saved to /out (no vocab pruning, draft_vocab_size=64)\n"
    )


def make_export(
    root: Path,
    method: str,
    *,
    config: Mapping[str, Any] | None = None,
    drop: Sequence[str] = (),
    extra: Mapping[str, tuple[str, Sequence[int]]] | None = None,
    reshape: Mapping[str, Sequence[int]] | None = None,
    dtype: str = "BF16",
    payloads: Mapping[str, bytes] | None = None,
    log: str | None = "default",
    sparse: bool = False,
) -> Path:
    export_dir = root / f"export-{method}"
    export_dir.mkdir(parents=True)
    cfg = dict(config or tiny_serving_config(method))
    (export_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    shapes = validate_export.expected_tensor_shapes(cfg, method)
    tensors: dict[str, tuple[str, Sequence[int]]] = {
        name: (dtype, (reshape or {}).get(name, shape)) for name, shape in shapes.items() if name not in drop
    }
    tensors.update(extra or {})
    write_safetensors(
        export_dir / "model.safetensors",
        tensors,
        payloads=payloads,
        metadata={"torchspec_version": "0.1.0"},
        sparse=sparse,
    )
    if log == "default":
        log = convert_log(method, len(tensors))
    if log is not None:
        (export_dir / "convert.log").write_text(log, encoding="utf-8")
    return export_dir


def validate(export_dir: Path, method: str, **overrides: Any) -> dict[str, Any]:
    options = validate_export.ValidationOptions(method=method, profile=overrides.pop("profile", "generic"), **overrides)
    return validate_export.validate_export(export_dir, options)


def failed(report: Mapping[str, Any]) -> set[str]:
    return {check["name"] for check in report["checks"] if check["status"] == "fail"}


# ── validate_export ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("method", "count", "params"),
    [("dspark", 63, 1_004_177_409), ("dflash2", 81, 632_360_192)],
)
def test_expected_tensor_set_matches_qwen3_4b_contract(method: str, count: int, params: int) -> None:
    shapes = validate_export.expected_tensor_shapes(qwen3_4b_serving_config(method), method)

    assert len(shapes) == count
    assert sum(math.prod(shape) for shape in shapes.values()) == params
    assert shapes["fc.weight"] == (2560, 12800)
    assert not any(name.startswith(("lm_head", "fc_norm", "context_", "final_norm", "midlayer")) for name in shapes)
    assert not {"d2t", "t2d"} & set(shapes)
    if method == "dspark":
        assert shapes["embed_tokens.weight"] == (151936, 2560)
        assert shapes["markov_head.markov_w1.weight"] == (151936, 256)
        assert shapes["markov_head.markov_w2.weight"] == (151936, 256)
        assert shapes["confidence_head.proj.weight"] == (1, 2816)
        assert shapes["confidence_head.proj.bias"] == (1,)
    else:
        assert "embed_tokens.weight" not in shapes
        assert shapes["layers.4.attention_conv.base_kernel"] == (2, 2, 2560)
        assert shapes["layers.0.mlp_conv.kernel_projection.weight"] == (640, 2560)
        assert shapes["candidate_selector.predecessor_codebook"] == (151936, 256)
        assert shapes["candidate_selector.successor_codebook"] == (151936, 256)
        assert shapes["candidate_selector.hidden_projection.weight"] == (256, 2560)


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_qwen3_4b_serving_config_passes_exact_rules(method: str) -> None:
    checks = validate_export.check_config(qwen3_4b_serving_config(method), method, profile="qwen3-4b")

    assert [check.name for check in checks if check.status != "pass"] == []


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_full_size_qwen3_4b_export_validates(tmp_path: Path, method: str) -> None:
    # Sparse (all-zero) weights with the real shapes: exercises the strict default
    # profile, the 63/81 tensor counts and a multi-GB pure-python NaN/Inf scan.
    export_dir = make_export(tmp_path, method, config=qwen3_4b_serving_config(method), sparse=True)

    report = validate(export_dir, method, profile="qwen3-4b", finite_scan="python")

    assert report["status"] == "pass", report["failures"]
    assert report["tensor_count"] == (63 if method == "dspark" else 81)
    assert report["finite_scan_backend"] == "python"


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_tiny_export_passes_generic_profile(tmp_path: Path, method: str) -> None:
    report = validate(make_export(tmp_path, method), method)

    assert report["status"] == "pass", report["failures"]
    assert report["serving"] == {
        "num_speculative_tokens": 7,
        "vllm_method": "dspark" if method == "dspark" else "dflash",
    }
    assert set(report["files"]) == {"config.json", "model.safetensors", "convert.log"}


def _cfg(method: str, **changes: Any) -> dict[str, Any]:
    config = tiny_serving_config(method)
    for key, value in changes.items():
        if value is _DELETE:
            config.pop(key, None)
        else:
            config[key] = value
    return config


_DELETE = object()
_NESTED_DFLASH2 = {**tiny_serving_config("dflash2")["dflash_config"], "sample_from_anchor": True}


@pytest.mark.parametrize(
    ("method", "kwargs", "expected"),
    [
        ("dspark", {"drop": ["markov_head.markov_w2.weight"]}, "tensors.missing"),
        ("dspark", {"drop": ["confidence_head.proj.bias"]}, "tensors.missing"),
        ("dspark", {"extra": {"lm_head.weight": ("BF16", (64, 32))}}, "tensors.unexpected"),
        ("dflash2", {"extra": {"d2t": ("BF16", (64,))}}, "tensors.unexpected"),
        ("dflash2", {"extra": {"context_proj.weight": ("BF16", (32, 96))}}, "tensors.unexpected"),
        (
            "dflash2",
            {
                "drop": ["candidate_selector.successor_codebook"],
                "extra": {"candidate_selector.successor_codebook.weight": ("BF16", (64, 4))},
            },
            "tensors.unexpected",
        ),
        ("dspark", {"reshape": {"fc.weight": (32, 64)}}, "tensors.shapes"),
        ("dflash2", {"reshape": {"layers.1.mlp_conv.kernel_projection.weight": (32, 32)}}, "tensors.shapes"),
        ("dspark", {"dtype": "F32"}, "tensors.dtype_bf16"),
        ("dspark", {"payloads": {"norm.weight": bf16_payload(32, {3: 0x7FC0})}}, "tensors.finite"),
        ("dflash2", {"payloads": {"hidden_norm.weight": bf16_payload(32, {0: 0xFF80})}}, "tensors.finite"),
        ("dspark", {"config": _cfg("dspark", sample_from_anchor=_DELETE)}, "config.sample_from_anchor"),
        ("dspark", {"config": _cfg("dspark", sample_from_anchor=False)}, "config.sample_from_anchor"),
        ("dspark", {"config": _cfg("dspark", dflash_config={"sample_from_anchor": True})}, "config.sample_from_anchor"),
        ("dflash2", {"config": _cfg("dflash2", dflash_config=_NESTED_DFLASH2)}, "config.sample_from_anchor"),
        ("dspark", {"config": _cfg("dspark", eagle_aux_hidden_state_layer_ids=[1, 3, 4])}, "config.layer_id_overrides"),
        ("dflash2", {"config": _cfg("dflash2", dspark_target_layer_ids=[1, 3, 4])}, "config.layer_id_overrides"),
        ("dspark", {"config": _cfg("dspark", max_position_embeddings=8192)}, "config.max_position_embeddings"),
        ("dspark", {"config": _cfg("dspark", block_size=16)}, "config.block_size"),
        ("dspark", {"config": _cfg("dspark", target_layer_ids=[3, 1, 4])}, "config.target_layer_ids"),
        ("dspark", {"config": _cfg("dspark", num_target_layers=3)}, "config.num_target_layers"),
        ("dspark", {"config": _cfg("dspark", enable_confidence_head=_DELETE)}, "config.required_fields"),
        ("dspark", {"config": _cfg("dspark", rope_theta=_DELETE)}, "config.rope_theta"),
        ("dspark", {"config": _cfg("dspark", num_anchors=512)}, "config.exact_fields"),
        ("dspark", {"config": _cfg("dspark", model_type="qwen3_dspark")}, "config.model_type"),
        ("dspark", {"config": _cfg("dspark", architectures=["DSparkDraftModel"])}, "config.architectures"),
        ("dspark", {"config": _cfg("dspark", draft_vocab_size=32)}, "config.draft_vocab_size"),
        ("dflash2", {"config": _cfg("dflash2", block_size=8)}, "config.dflash2_no_top_level_leftovers"),
        ("dflash2", {"config": _cfg("dflash2", is_causal=True)}, "config.is_causal"),
        ("dflash2", {"config": _cfg("dflash2", layer_types=["sliding_attention"] * 2)}, "config.layer_types"),
        (
            "dspark",
            {"log": convert_log("dspark", 30) + "WARNING Missing keys: ['norm.weight']\n"},
            "convert_log.no_key_mismatch",
        ),
        (
            "dspark",
            {"log": convert_log("dspark", 30) + "WARNING Unexpected keys: ['x']\n"},
            "convert_log.no_key_mismatch",
        ),
        ("dflash2", {"log": None}, "convert_log.present"),
    ],
)
def test_validator_rejects_bad_exports(tmp_path: Path, method: str, kwargs: dict[str, Any], expected: str) -> None:
    report = validate(make_export(tmp_path, method, **kwargs), method)

    assert report["status"] == "fail"
    assert expected in failed(report), report["failures"]


def test_validator_rejects_head_dim_missing(tmp_path: Path) -> None:
    config = _cfg("dspark", head_dim=_DELETE)
    export_dir = make_export(tmp_path, "dspark", config={**config, "head_dim": 8})
    (export_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    report = validate(export_dir, "dspark")

    assert {"config.head_dim", "config.required_fields", "tensors.expected_shapes"} <= failed(report)


@pytest.mark.parametrize(
    "stray", ["pytorch_model.bin", "model-00001-of-00002.safetensors", "model.safetensors.index.json"]
)
def test_validator_rejects_stray_files(tmp_path: Path, stray: str) -> None:
    export_dir = make_export(tmp_path, "dspark")
    (export_dir / stray).write_bytes(b"stale")

    report = validate(export_dir, "dspark")

    assert report["status"] == "fail"
    assert failed(report) & {"files.no_stray_files", "files.layout"}


def test_validator_rejects_subdirectory_and_truncated_weights(tmp_path: Path) -> None:
    export_dir = make_export(tmp_path, "dflash2")
    (export_dir / "iter_0000011").mkdir()
    assert "files.no_stray_files" in failed(validate(export_dir, "dflash2"))

    other = make_export(tmp_path / "b", "dflash2")
    weights = other / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-2])
    report = validate(other, "dflash2")
    assert "export.parse" in failed(report)
    assert "truncated" in " ".join(report["failures"])


def test_validator_accepts_matching_sharded_index(tmp_path: Path) -> None:
    export_dir = make_export(tmp_path, "dspark")
    config = json.loads((export_dir / "config.json").read_text())
    shapes = validate_export.expected_tensor_shapes(config, "dspark")
    names = sorted(shapes)
    halves = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    (export_dir / "model.safetensors").unlink()
    weight_map = {}
    for shard, members in halves.items():
        write_safetensors(export_dir / shard, {name: ("BF16", shapes[name]) for name in members})
        weight_map.update(dict.fromkeys(members, shard))
    index = export_dir / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")

    assert validate(export_dir, "dspark")["status"] == "pass"

    weight_map[names[0]] = "model-00002-of-00002.safetensors"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    assert "files.index_matches_shards" in failed(validate(export_dir, "dspark"))


def test_safetensors_framing_rejects_gaps_and_overlaps(tmp_path: Path) -> None:
    def write(header: dict[str, Any], data: bytes) -> Path:
        raw = json.dumps(header).encode()
        path = tmp_path / f"f{len(list(tmp_path.iterdir()))}.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)
        return path

    ok = write({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4)
    assert set(validate_export.read_safetensors_header(ok).tensors) == {"a"}
    gap = write(
        {
            "a": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]},
            "b": {"dtype": "BF16", "shape": [1], "data_offsets": [4, 6]},
        },
        b"\0" * 6,
    )
    overlap = write(
        {
            "a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "b": {"dtype": "BF16", "shape": [1], "data_offsets": [2, 4]},
        },
        b"\0" * 4,
    )
    wrong_size = write({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 4)
    trailing = write({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}, b"\0" * 6)
    for path in (gap, overlap, wrong_size, trailing):
        with pytest.raises(validate_export.ExportValidationError):
            validate_export.read_safetensors_header(path)


def test_nonfinite_scan_is_exact_for_both_backends(tmp_path: Path) -> None:
    specials = {
        0: 0x7F80,  # +inf
        1: 0xFF80,  # -inf
        2: 0x7FC0,  # nan
        3: 0xFFC1,  # -nan
        4: 0x7F7F,  # max finite
        5: 0xFF7F,  # min finite
        6: 0x8000,  # -0
        7: 0x7F81,  # nan (low mantissa)
    }
    path = tmp_path / "x.safetensors"
    write_safetensors(
        path,
        {"t": ("BF16", (1000,)), "clean": ("BF16", (10,)), "f32": ("F32", (3,))},
        payloads={"t": bf16_payload(1000, specials), "f32": struct.pack("<fff", 1.0, math.inf, math.nan)},
    )
    header = validate_export.read_safetensors_header(path)

    found, backend = validate_export.count_nonfinite(path, header.tensors.values(), "python")
    assert backend == "python"
    assert found == {"t": {"nan": 3, "inf": 2}, "f32": {"nan": 1, "inf": 1}}
    try:
        import numpy  # noqa: F401
    except ImportError:
        return
    assert validate_export.count_nonfinite(path, header.tensors.values(), "numpy") == (found, "numpy")


def test_dspark_target_embedding_must_be_bitwise_equal(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps({"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 6}), encoding="utf-8"
    )
    write_safetensors(target / "model.safetensors", {"model.embed_tokens.weight": ("BF16", (64, 32))})
    export_dir = make_export(tmp_path, "dspark")

    assert validate(export_dir, "dspark", target_model_path=target)["status"] == "pass"

    write_safetensors(
        target / "model.safetensors",
        {"model.embed_tokens.weight": ("BF16", (64, 32))},
        payloads={"model.embed_tokens.weight": bf16_payload(64 * 32, {5: 0x3F80})},
    )
    assert "target.embedding" in failed(validate(export_dir, "dspark", target_model_path=target))
    (target / "config.json").write_text(
        json.dumps({"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 36}), encoding="utf-8"
    )
    assert "target.geometry" in failed(validate(export_dir, "dspark", target_model_path=target))


def test_target_geometry_is_read_from_text_config_of_a_multimodal_wrapper(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    # Qwen3.5-style wrapper: the language model's geometry lives under text_config only.
    text = {"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 6}
    (target / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": text}), encoding="utf-8")
    write_safetensors(target / "model.safetensors", {"model.embed_tokens.weight": ("BF16", (64, 32))})
    export_dir = make_export(tmp_path, "dspark")
    assert validate(export_dir, "dspark", target_model_path=target)["status"] == "pass"
    text["num_hidden_layers"] = 36
    (target / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": text}), encoding="utf-8")
    assert "target.geometry" in failed(validate(export_dir, "dspark", target_model_path=target))


def test_training_config_and_aux_layer_cross_checks(tmp_path: Path) -> None:
    export_dir = make_export(tmp_path, "dflash2")
    training = tiny_serving_config("dflash2")
    training.update({"model_type": "qwen3_dflash2", "target_num_hidden_layers": 6, "num_target_layers": 3})
    path = tmp_path / "train.json"
    path.write_text(json.dumps(training), encoding="utf-8")

    assert validate(export_dir, "dflash2", training_draft_config=path, aux_layers=(1, 3, 4))["status"] == "pass"
    assert "training.aux_layers" in failed(validate(export_dir, "dflash2", aux_layers=(1, 3, 5)))
    training["dflash_config"] = {**training["dflash_config"], "mask_token_id": 61}
    path.write_text(json.dumps(training), encoding="utf-8")
    assert "training_config.consistent" in failed(validate(export_dir, "dflash2", training_draft_config=path))


def test_validator_cli_exit_codes_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    export_dir = make_export(tmp_path, "dspark")
    report_path = tmp_path / "reports" / "validation.json"

    rc = validate_export.main(
        [
            "--export-dir",
            str(export_dir),
            "--method",
            "dspark",
            "--profile",
            "generic",
            "--report-out",
            str(report_path),
        ]
    )
    assert rc == 0
    assert json.loads(report_path.read_text())["status"] == "pass"
    assert json.loads(capsys.readouterr().out)["status"] == "pass"

    (export_dir / "old.bin").write_bytes(b"x")
    assert validate_export.main(["--export-dir", str(export_dir), "--method", "dspark", "--profile", "generic"]) == 1
    # The strict default profile rejects tiny geometry.
    (export_dir / "old.bin").unlink()
    assert validate_export.main(["--export-dir", str(export_dir), "--method", "dspark"]) == 1


# ── export_draft ────────────────────────────────────────────────────────────


def _converter_config(method: str) -> dict[str, Any]:
    """What TorchSpec's converter writes before Quark's normalization (V-sim section 2.2/2.3)."""
    config = qwen3_4b_serving_config(method)
    if method == "dspark":
        config["num_target_layers"] = 5
        for key in ("sample_from_anchor", "block_size", "layer_types"):
            config.pop(key)
    return config


def test_normalize_dspark_serving_config() -> None:
    raw = {**_converter_config("dspark"), "eagle_aux_hidden_state_layer_ids": [1, 9, 17, 25, 33]}

    config, changes = export_draft.normalize_serving_config("dspark", raw)

    assert config["model_type"] == "qwen3"
    assert config["num_target_layers"] == 36
    assert config["block_size"] == 7
    assert config["sample_from_anchor"] is True
    assert "eagle_aux_hidden_state_layer_ids" not in config
    assert config["target_layer_ids"] == [1, 9, 17, 25, 33]
    assert len(changes) == 4
    again, more = export_draft.normalize_serving_config("dspark", config)
    assert again == config and more == []
    assert [c.name for c in validate_export.check_config(config, "dspark") if c.status != "pass"] == []


def test_normalize_dflash2_keeps_serving_output() -> None:
    raw = _converter_config("dflash2")

    config, changes = export_draft.normalize_serving_config("dflash2", raw)

    assert config == raw and changes == []


@pytest.mark.parametrize(
    ("method", "mutate", "message"),
    [
        ("dspark", lambda c: c.update(block_size=16), "block_size"),
        ("dspark", lambda c: c.update(sample_from_anchor=False), "sample_from_anchor"),
        ("dspark", lambda c: c.update(dflash_config={"sample_from_anchor": True}), "nested"),
        ("dspark", lambda c: c.update(dflash_config={"block_size": 7}), "dflash_config"),
        ("dspark", lambda c: c.update(dspark_target_layer_ids=[1]), "dspark_target_layer_ids"),
        ("dspark", lambda c: c.pop("target_num_hidden_layers"), "target_num_hidden_layers"),
        ("dspark", lambda c: c.update(model_type="qwen3_dspark"), "model_type"),
        ("dflash2", lambda c: c["dflash_config"].update(sample_from_anchor=True), "sample_from_anchor"),
        ("dflash2", lambda c: c.update(sample_from_anchor=True), "sample_from_anchor"),
        ("dflash2", lambda c: c.update(eagle_aux_hidden_state_layer_ids=[1]), "eagle_aux"),
        ("dflash2", lambda c: c.update(target_layer_ids=[1, 9, 17, 25, 33]), "survived"),
        ("dflash2", lambda c: c["dflash_config"].update(block_size=16), "block_size"),
        ("dflash2", lambda c: c.update(architectures=["Qwen3DSparkModel"]), "architectures"),
    ],
)
def test_normalize_rejects_unsafe_configs(method: str, mutate: Any, message: str) -> None:
    raw = json.loads(json.dumps(_converter_config(method)))
    mutate(raw)

    with pytest.raises(export_draft.ExportError, match=message):
        export_draft.normalize_serving_config(method, raw)


def _training_json(method: str) -> dict[str, Any]:
    config = tiny_serving_config(method)
    config["model_type"] = f"qwen3_{method}"
    config.pop("_torchspec_version")
    config.pop("torch_dtype")
    config.pop("draft_vocab_size")
    if method == "dspark":
        config.pop("sample_from_anchor")
        config["num_target_layers"] = 3
    else:
        config["target_num_hidden_layers"] = config.pop("num_target_layers")
        config["num_target_layers"] = 3
        config["target_hidden_size"] = 32
    return config


def test_check_training_config_rejects_mismatches() -> None:
    export_draft.check_training_config("dspark", _training_json("dspark"))
    export_draft.check_training_config("dflash2", _training_json("dflash2"))
    with pytest.raises(export_draft.ExportError, match="architectures"):
        export_draft.check_training_config("dflash2", _training_json("dspark"))
    with pytest.raises(export_draft.ExportError, match="model_type"):
        export_draft.check_training_config("dspark", {**_training_json("dspark"), "model_type": "qwen3"})
    with pytest.raises(export_draft.ExportError, match="pruning"):
        export_draft.check_training_config("dspark", {**_training_json("dspark"), "draft_vocab_size": 32})
    with pytest.raises(export_draft.ExportError, match="sample_from_anchor"):
        export_draft.check_training_config("dflash2", {**_training_json("dflash2"), "sample_from_anchor": True})


def _make_checkpoint(stage: Path, iteration: int = 11) -> Path:
    checkpoints = stage / "train" / "checkpoints"
    iter_dir = checkpoints / f"iter_{iteration:07d}"
    (iter_dir / "model").mkdir(parents=True)
    (iter_dir / "model" / ".metadata").write_bytes(b"metadata")
    (iter_dir / "model" / "__0_0.distcp").write_bytes(b"shard-bytes")
    (iter_dir / "meta.json").write_text(json.dumps({"global_step": 10, "step": 10, "world_size": 1}))
    (checkpoints / "latest_checkpointed_iteration.txt").write_text(str(iteration))
    return iter_dir


def test_checkpoint_resolution_digest_and_location_rules(tmp_path: Path) -> None:
    stage = tmp_path / "lineage" / "stages" / "quick"
    iter_dir = _make_checkpoint(stage)

    ref = export_draft.resolve_checkpoint(iter_dir / "model")
    assert ref.iter_dir == iter_dir.resolve() and ref.iteration == 11
    digest = export_draft.checkpoint_digest(ref)
    assert set(digest["files"]) == {"model/.metadata", "model/__0_0.distcp"}
    assert digest == export_draft.checkpoint_digest(export_draft.resolve_checkpoint(iter_dir))
    assert digest["meta"] == {"global_step": 10, "step": 10, "world_size": 1}

    export_draft.assert_outside_checkpoints(stage / "exports", ref)
    for bad in (stage / "train" / "checkpoints" / "exports", iter_dir / "hf", stage / "train" / "checkpoints"):
        with pytest.raises(export_draft.ExportError):
            export_draft.assert_outside_checkpoints(bad, ref)
    other = tmp_path / "other_run" / "checkpoints"
    other.mkdir(parents=True)
    (other / "latest_checkpointed_iteration.txt").write_text("3")
    with pytest.raises(export_draft.ExportError, match="checkpoints directory"):
        export_draft.assert_outside_checkpoints(other / "x", ref)
    (iter_dir / "meta.json").unlink()
    with pytest.raises(export_draft.ExportError, match="meta.json"):
        export_draft.resolve_checkpoint(iter_dir)


def test_detect_git_head_without_git_binary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    git = repo / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(TORCHSPEC_COMMIT + "\n")
    assert export_draft.detect_git_head(repo) == TORCHSPEC_COMMIT

    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text(f"# pack-refs\n{TORCHSPEC_COMMIT} refs/heads/main\n")
    assert export_draft.detect_git_head(repo) == TORCHSPEC_COMMIT

    (git / "HEAD").write_text("d" * 40 + "\n")
    assert export_draft.detect_git_head(repo) == "d" * 40

    worktree = tmp_path / "wt"
    worktree.mkdir()
    (git / "worktrees" / "wt").mkdir(parents=True)
    (git / "worktrees" / "wt" / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "worktrees" / "wt" / "commondir").write_text("../..\n")
    (worktree / ".git").write_text(f"gitdir: {git / 'worktrees' / 'wt'}\n")
    assert export_draft.detect_git_head(worktree) == TORCHSPEC_COMMIT
    assert export_draft.detect_git_head(tmp_path / "missing") is None


_FAKE_CONVERTER = r"""
import argparse, json, os, struct, sys, importlib.util, math
spec = importlib.util.spec_from_file_location("ve", os.environ["QSD_VALIDATE_EXPORT"])
ve = importlib.util.module_from_spec(spec); sys.modules["ve"] = ve; spec.loader.exec_module(ve)
p = argparse.ArgumentParser()
for flag in ("--input-dir", "--output-dir", "--config", "--target-model-path", "--embedding-key", "--dtype"):
    p.add_argument(flag)
p.add_argument("--vllm", action="store_true")
a = p.parse_args()
mode = os.environ.get("FAKE_CONVERTER_MODE", "ok")
assert a.dtype == "bfloat16" and a.vllm and a.embedding_key == "model.embed_tokens"
if mode == "fail":
    print("Traceback (most recent call last):\nRuntimeError: boom"); sys.exit(3)
if os.path.exists(a.output_dir):
    sys.exit("Output directory exists")
raw = json.load(open(a.config))
method = "dspark" if raw["architectures"] == ["Qwen3DSparkModel"] else "dflash2"
cfg = json.loads(json.dumps(raw))
if method == "dflash2":
    nested = dict(cfg.get("dflash_config") or {})
    for key in ("block_size", "conv_group_size", "conv_kernel_size", "mask_token_id", "selector_rank", "selector_top_k", "target_layer_ids"):
        if key in cfg and key not in nested:
            nested[key] = cfg[key]
        cfg.pop(key, None)
    cfg["dflash_config"] = nested
    depth = cfg.pop("target_num_hidden_layers", None)
    if depth is not None:
        cfg["num_target_layers"] = depth
    cfg.pop("target_hidden_size", None)
cfg["model_type"] = "qwen3"
cfg["draft_vocab_size"] = raw["vocab_size"]; cfg["_torchspec_version"] = "0.1.0"; cfg["torch_dtype"] = "bfloat16"
shapes = ve.expected_tensor_shapes(cfg, method)
target = ve.read_safetensors_header(os.path.join(a.target_model_path, "model.safetensors"))
embed = target.tensors["model.embed_tokens.weight"]
with open(target.path, "rb") as f:
    f.seek(embed.begin); embed_bytes = f.read(embed.end - embed.begin)
os.makedirs(a.output_dir)
header, blobs, off = {}, [], 0
for name, shape in shapes.items():
    n = math.prod(shape)
    data = embed_bytes if name == "embed_tokens.weight" else struct.pack("<H", 0x3C23) * n
    if mode == "nan" and name == "norm.weight":
        data = struct.pack("<H", 0x7FC0) + data[2:]
    header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [off, off + len(data)]}
    off += len(data); blobs.append(data)
header["__metadata__"] = {"torchspec_version": "0.1.0"}
hb = json.dumps(header).encode()
with open(os.path.join(a.output_dir, "model.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb); f.write(b"".join(blobs))
json.dump(cfg, open(os.path.join(a.output_dir, "config.json"), "w"), indent=2)
if mode == "extra_file":
    open(os.path.join(a.output_dir, "pytorch_model.bin"), "wb").write(b"x")
extracted = len(shapes) + (1 if method == "dflash2" else 0)
print(f"[t] INFO Extracted {extracted} model weight keys (skipped 0 non-draft keys)")
if mode == "missing_keys":
    print("[t] WARNING Missing keys: ['markov_head.markov_w2.weight']")
print(f"[t] INFO Model saved to {a.output_dir} (no vocab pruning, draft_vocab_size={cfg['vocab_size']})")
"""


class _ExportFixture:
    def __init__(self, root: Path, method: str) -> None:
        self.root = root
        self.method = method
        self.stage = root / "run" / method / "lineages" / "l1" / "stages" / "quick"
        self.iter_dir = _make_checkpoint(self.stage)
        self.config = self.stage / "draft_config.json"
        self.config.write_text(json.dumps(_training_json(method)), encoding="utf-8")
        self.target = root / "models" / "target"
        self.target.mkdir(parents=True)
        (self.target / "config.json").write_text(
            json.dumps({"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 6}), encoding="utf-8"
        )
        write_safetensors(self.target / "model.safetensors", {"model.embed_tokens.weight": ("BF16", (64, 32))})
        self.torchspec = root / "TorchSpec"
        (self.torchspec / ".git").mkdir(parents=True)
        (self.torchspec / ".git" / "HEAD").write_text(TORCHSPEC_COMMIT + "\n")
        self.converter = root / "fake_convert_to_hf.py"
        self.converter.write_text(_FAKE_CONVERTER, encoding="utf-8")
        self.exports = self.stage / "exports"

    def argv(self, *extra: str) -> list[str]:
        return [
            "--method",
            self.method,
            "--checkpoint",
            str(self.iter_dir),
            "--config",
            str(self.config),
            "--target-model-path",
            str(self.target),
            "--exports-root",
            str(self.exports),
            "--torchspec-dir",
            str(self.torchspec),
            "--converter-script",
            str(self.converter),
            "--profile",
            "generic",
            *extra,
        ]


@pytest.fixture
def fake_converter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QSD_VALIDATE_EXPORT", str(_SCRIPTS / "validate_export.py"))
    monkeypatch.setenv("FAKE_CONVERTER_MODE", "ok")


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_export_draft_publishes_content_addressed_export(
    tmp_path: Path,
    method: str,
    fake_converter_env: None,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(export_draft.logger.logger, "handlers", [caplog.handler])
    fixture = _ExportFixture(tmp_path, method)
    result_json = tmp_path / "result.json"

    assert export_draft.main(fixture.argv("--result-json", str(result_json), "--aux-layers", "1,3,4")) == 0

    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    manifest = json.loads(result_json.read_text())
    export_dir = Path(manifest["export_dir"])
    assert printed == {"status": "ok", "export_dir": str(export_dir), "content_sha256": manifest["content_sha256"]}
    assert export_dir.parent == fixture.exports.resolve()
    assert export_dir.name == manifest["content_sha256"][:16]
    assert sorted(p.name for p in export_dir.iterdir()) == [
        "config.json",
        "convert.log",
        "export_manifest.json",
        "model.safetensors",
    ]
    assert [p.name for p in fixture.exports.iterdir()] == [export_dir.name]
    assert manifest["torchspec"]["commit"] == TORCHSPEC_COMMIT
    assert manifest["torchspec"]["commit_source"] == "git"
    assert "--prune-vocab" not in manifest["torchspec"]["command"]
    assert "--force" not in manifest["torchspec"]["command"]
    assert manifest["torchspec"]["command"][manifest["torchspec"]["command"].index("--config") + 1] == str(
        fixture.config.resolve()
    )
    assert manifest["source_checkpoint"]["iteration"] == 11
    assert (
        manifest["source_checkpoint"]["model_tree_sha256"]
        == export_draft.checkpoint_digest(export_draft.resolve_checkpoint(fixture.iter_dir))["model_tree_sha256"]
    )
    assert manifest["draft_config"]["sha256"] == hashlib.sha256(fixture.config.read_bytes()).hexdigest()
    assert manifest["validation"]["status"] == "pass"
    assert manifest["serving"]["num_speculative_tokens"] == 7
    config = json.loads((export_dir / "config.json").read_text())
    if method == "dspark":
        assert config["num_target_layers"] == 6 and config["sample_from_anchor"] is True and config["block_size"] == 7
    else:
        assert "sample_from_anchor" not in json.dumps(config) and config["num_target_layers"] == 6

    report = validate(
        export_dir,
        method,
        require_manifest=True,
        expect_content_address=True,
        expected_torchspec_commit=TORCHSPEC_COMMIT,
        target_model_path=fixture.target,
        training_draft_config=fixture.config,
    )
    assert report["status"] == "pass", report["failures"]

    # Exports are immutable: an identical re-export refuses the existing address.
    assert export_draft.main(fixture.argv()) == 1
    assert "already exists" in caplog.text
    assert [p.name for p in fixture.exports.iterdir() if not p.name.startswith(".failed-")] == [export_dir.name]

    # Tampering after publication is caught by the manifest hashes.
    (export_dir / "config.json").write_text(json.dumps({**config, "rms_norm_eps": 1e-5}), encoding="utf-8")
    assert "manifest.file_hashes" in failed(validate(export_dir, method, require_manifest=True))


def test_validate_export_reads_the_geometry_under_a_nested_text_config(
    tmp_path: Path, fake_converter_env: None, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _ExportFixture(tmp_path, "dflash2")
    result_json = tmp_path / "result.json"
    assert export_draft.main(fixture.argv("--result-json", str(result_json), "--aux-layers", "1,3,4")) == 0
    capsys.readouterr()
    export_dir = Path(json.loads(result_json.read_text())["export_dir"])
    flat = json.loads((fixture.target / "config.json").read_text())

    # A multimodal target (Qwen3.5) keeps the language model's geometry under text_config.
    (fixture.target / "config.json").write_text(json.dumps({"model_type": "wrapper", "text_config": flat}))
    report = validate(export_dir, "dflash2", target_model_path=fixture.target)
    assert report["status"] == "pass", report["failures"]

    # A mismatch inside text_config is still caught.
    nested = {"model_type": "wrapper", "text_config": {**flat, "hidden_size": 48}}
    (fixture.target / "config.json").write_text(json.dumps(nested))
    assert "target.geometry" in failed(validate(export_dir, "dflash2", target_model_path=fixture.target))


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("fail", "converter exited"),
        ("missing_keys", "convert_log.no_key_mismatch"),
        ("nan", "tensors.finite"),
        ("extra_file", "converter produced"),
    ],
)
def test_export_draft_failures_leave_no_publishable_dir(
    tmp_path: Path, mode: str, message: str, fake_converter_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CONVERTER_MODE", mode)
    fixture = _ExportFixture(tmp_path, "dspark")

    with pytest.raises(export_draft.ExportError, match=message):
        export_draft.export_draft(
            export_draft.ExportRequest(
                method="dspark",
                checkpoint=fixture.iter_dir,
                draft_config=fixture.config,
                target_model_path=fixture.target,
                exports_root=fixture.exports,
                torchspec_dir=fixture.torchspec,
                converter_script=fixture.converter,
                profile="generic",
            )
        )
    names = [p.name for p in fixture.exports.iterdir()]
    assert len(names) == 1 and names[0].startswith(".failed-") and names[0].endswith(".convert.log")


def test_export_draft_refuses_unsafe_requests(tmp_path: Path, fake_converter_env: None) -> None:
    fixture = _ExportFixture(tmp_path, "dflash2")

    def request(**changes: Any) -> Any:
        fields = {
            "method": "dflash2",
            "checkpoint": fixture.iter_dir,
            "draft_config": fixture.config,
            "target_model_path": fixture.target,
            "exports_root": fixture.exports,
            "torchspec_dir": fixture.torchspec,
            "converter_script": fixture.converter,
            "profile": "generic",
        }
        fields.update(changes)
        return export_draft.ExportRequest(**fields)

    with pytest.raises(export_draft.ExportError, match="checkpoint tree"):
        export_draft.export_draft(request(exports_root=fixture.iter_dir.parent / "hf"))
    with pytest.raises(export_draft.ExportError, match="expected"):
        export_draft.export_draft(request(torchspec_commit="0" * 40))
    (fixture.torchspec / ".git" / "HEAD").unlink()
    with pytest.raises(export_draft.ExportError, match="allow-unverified-torchspec"):
        export_draft.export_draft(request())
    with pytest.raises(export_draft.ExportError, match="embedding"):
        export_draft.export_draft(request(embedding_key="model.embed.weight", allow_unverified_torchspec=True))
    with pytest.raises(export_draft.ExportError, match="architectures"):
        export_draft.export_draft(request(method="dspark", allow_unverified_torchspec=True))
    manifest = export_draft.export_draft(request(allow_unverified_torchspec=True))
    assert manifest["torchspec"]["commit_source"] == "asserted"
    assert not fixture.iter_dir.parent.joinpath("iter_0000011_hf").exists()


def _design_training_json(method: str) -> dict[str, Any]:
    """The DESIGN section-6 TorchSpec training JSON for Qwen3-4B (TorchSpec semantics)."""
    common = {
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rope_theta": 1000000.0,
        "vocab_size": 151936,
        "num_hidden_layers": 5,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "num_target_layers": 5,
        "target_num_hidden_layers": 36,
        "target_hidden_size": 2560,
        "layer_types": ["full_attention"] * 5,
        "tie_word_embeddings": False,
    }
    if method == "dspark":
        return {
            "architectures": ["Qwen3DSparkModel"],
            "model_type": "qwen3_dspark",
            **common,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "mask_token_id": 151669,
            "markov_rank": 256,
            "markov_head_type": "vanilla",
            "enable_confidence_head": True,
            "confidence_head_with_markov": True,
            "block_size": 7,
        }
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3_dflash2",
        **common,
        "is_causal": False,
        "dflash_config": {
            "block_size": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [1, 9, 17, 25, 33],
            "mask_token_id": 151669,
        },
    }


def _converter_transform(raw: Mapping[str, Any]) -> dict[str, Any]:
    """TorchSpec 076a738 ``_fixup_export_config`` + ``_save_without_vocab_pruning`` on a training JSON."""
    config: dict[str, Any] = json.loads(json.dumps(raw))
    if config.get("architectures") == ["DFlash2DraftModel"]:
        nested = dict(config.get("dflash_config") or {})
        for key in ("block_size", "conv_group_size", "conv_kernel_size", "mask_token_id", "selector_rank"):
            if key in config and key not in nested:
                nested[key] = config[key]
            config.pop(key, None)
        for key in ("selector_top_k", "target_layer_ids"):
            if key in config and key not in nested:
                nested[key] = config[key]
            config.pop(key, None)
        config["dflash_config"] = nested
        depth = config.pop("target_num_hidden_layers", None)
        if depth is not None:
            config["num_target_layers"] = depth
        config.pop("target_hidden_size", None)
    config["model_type"] = "qwen3"
    config.update({"draft_vocab_size": raw["vocab_size"], "_torchspec_version": "0.1.0", "torch_dtype": "bfloat16"})
    return config


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_design_training_json_round_trips_to_strict_serving_config(method: str) -> None:
    raw = _design_training_json(method)
    export_draft.check_training_config(method, raw)

    config, _ = export_draft.normalize_serving_config(method, _converter_transform(raw))

    assert [c.name for c in validate_export.check_config(config, method) if c.status != "pass"] == []
    assert len(validate_export.expected_tensor_shapes(config, method)) == (63 if method == "dspark" else 81)


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_wp_a_geometry_json_round_trips_to_strict_serving_config(method: str) -> None:
    geometry = pytest.importorskip("quark.experimental.speculative_decoding.dflash_family.geometry")
    config_module = pytest.importorskip("quark.experimental.speculative_decoding.config")
    plan = getattr(config_module, "DSPARK_QWEN3_4B_PLAN" if method == "dspark" else "DFLASH2_QWEN3_4B_PLAN", None)
    if plan is None or not hasattr(geometry, "build_draft_config"):
        pytest.skip("WP-A geometry/config interface not available")
    raw = geometry.build_draft_config(plan)
    export_draft.check_training_config(method, raw)

    config, _ = export_draft.normalize_serving_config(method, _converter_transform(raw))

    assert [c.name for c in validate_export.check_config(config, method) if c.status != "pass"] == []
    assert validate_export.target_layer_ids(config, method) == [1, 9, 17, 25, 33]


@pytest.mark.skipif(
    not (
        os.environ.get("QSD_TORCHSPEC_DIR") and os.environ.get("QSD_QWEN3_4B_DIR") and os.environ.get("QSD_FULL_SCALE")
    ),
    reason="needs QSD_TORCHSPEC_DIR, QSD_QWEN3_4B_DIR and QSD_FULL_SCALE=1 (about 1 min and 10 GB RAM per method)",
)
@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_full_scale_qwen3_4b_export_with_real_converter(tmp_path: Path, method: str) -> None:
    torch = pytest.importorskip("torch")
    dcp = pytest.importorskip("torch.distributed.checkpoint")
    draft = pytest.importorskip("torchspec.models.draft")
    target = Path(os.environ["QSD_QWEN3_4B_DIR"])
    stage = tmp_path / "stage"
    iter_dir = _make_checkpoint(stage, 101)
    config_path = stage / "draft_config.json"
    config_path.write_text(json.dumps(_design_training_json(method)), encoding="utf-8")
    model = draft.AutoEagle3DraftModel.from_config(draft.AutoDraftModelConfig.from_file(str(config_path)))
    state = {
        f"model_state.model.draft_model.{key}": value.to(torch.bfloat16).contiguous()
        for key, value in model.state_dict().items()
    }
    for path in (iter_dir / "model").iterdir():
        path.unlink()
    dcp.save(state, checkpoint_id=str(iter_dir / "model"), no_dist=True)
    del model, state

    manifest = export_draft.export_draft(
        export_draft.ExportRequest(
            method=method,
            checkpoint=iter_dir,
            draft_config=config_path,
            target_model_path=target,
            exports_root=stage / "exports",
            torchspec_dir=Path(os.environ["QSD_TORCHSPEC_DIR"]),
            aux_layers=(1, 9, 17, 25, 33),
        )
    )

    report = validate(
        Path(manifest["export_dir"]),
        method,
        profile="qwen3-4b",
        target_model_path=target,
        training_draft_config=config_path,
        aux_layers=(1, 9, 17, 25, 33),
        require_manifest=True,
        expect_content_address=True,
        expected_torchspec_commit=TORCHSPEC_COMMIT,
    )
    assert report["status"] == "pass", report["failures"]
    assert report["parameter_count"] == (1_004_177_409 if method == "dspark" else 632_360_192)


@pytest.mark.skipif(not os.environ.get("QSD_TORCHSPEC_DIR"), reason="QSD_TORCHSPEC_DIR not set")
@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_export_draft_with_real_torchspec_converter(tmp_path: Path, method: str) -> None:
    """Runs TorchSpec's convert_to_hf.py on a tiny real DCP checkpoint (CPU container)."""
    torch = pytest.importorskip("torch")
    dcp = pytest.importorskip("torch.distributed.checkpoint")
    draft = pytest.importorskip("torchspec.models.draft")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    torchspec_dir = Path(os.environ["QSD_TORCHSPEC_DIR"])
    fixture = _ExportFixture(tmp_path, method)
    torch.manual_seed(0)
    safetensors_torch.save_file(
        {"model.embed_tokens.weight": torch.randn(64, 32).to(torch.bfloat16)}, str(fixture.target / "model.safetensors")
    )
    model = draft.AutoEagle3DraftModel.from_config(draft.AutoDraftModelConfig.from_file(str(fixture.config)))
    model = model.to(torch.bfloat16)
    state = {f"model_state.model.draft_model.{key}": value.contiguous() for key, value in model.state_dict().items()}
    for path in (fixture.iter_dir / "model").iterdir():
        path.unlink()
    dcp.save(state, checkpoint_id=str(fixture.iter_dir / "model"), no_dist=True)

    manifest = export_draft.export_draft(
        export_draft.ExportRequest(
            method=method,
            checkpoint=fixture.iter_dir,
            draft_config=fixture.config,
            target_model_path=fixture.target,
            exports_root=fixture.exports,
            torchspec_dir=torchspec_dir,
            profile="generic",
        )
    )

    export_dir = Path(manifest["export_dir"])
    report = validate(export_dir, method, require_manifest=True, expect_content_address=True)
    assert report["status"] == "pass", report["failures"]
    assert manifest["torchspec"]["commit"] == TORCHSPEC_COMMIT


# ── gate_suite ──────────────────────────────────────────────────────────────


def _write_task(path: Path, prompts: Sequence[str], *, blank_after: int | None = None) -> None:
    lines = []
    for index, prompt in enumerate(prompts):
        lines.append(json.dumps({"turns": [prompt, f"follow-up {index}"]}))
        if blank_after is not None and index == blank_after:
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_sample_task_reproduces_deepspec_run_dataset(tmp_path: Path) -> None:
    path = tmp_path / "task.jsonl"
    prompts = [f"prompt {index} \u2028 sep" for index in range(40)]
    _write_task(path, prompts, blank_after=5)

    rows = gate_suite.load_task_rows(path)
    assert [prompt for _, prompt in rows] == prompts
    assert rows[6][0] == 8  # 1-based source line after the blank line

    sampled = gate_suite.sample_task("task", rows, 25, seed=980406)
    expected = list(prompts)
    random.Random(980406).shuffle(expected)
    assert [row.prompt for row in sampled] == expected[:25]
    assert [row.sample_index for row in sampled] == list(range(25))
    assert gate_suite.sample_task("task", rows, 25, seed=980406) == sampled
    kept = gate_suite.sample_task("task", rows, 40)
    assert [row.prompt for row in kept] == prompts  # at or below the cap: file order, no shuffle
    assert sampled[0].to_json()["messages"] == [{"role": "user", "content": sampled[0].prompt}]


def test_allocate_spreads_evenly_with_caps() -> None:
    sizes = {"aime25": 30, "mt-bench": 80, "mbpp": 256, "a": 500, "b": 500, "c": 500, "d": 500, "e": 500}

    allocation = gate_suite.allocate(sizes, 300)
    assert sum(allocation.values()) == 300
    assert allocation["aime25"] == 30
    assert max(allocation.values()) - min(v for k, v in allocation.items() if k != "aime25") <= 1
    with pytest.raises(gate_suite.GateSuiteError):
        gate_suite.allocate({"x": 1}, 2)


def _fixture_eval_dir(root: Path) -> Path:
    eval_dir = root / "eval"
    eval_dir.mkdir(parents=True)
    for index, (task, _) in enumerate(gate_suite.TASKS):
        _write_task(eval_dir / f"{task}.jsonl", [f"{task} question {i}" for i in range(12 + 3 * index)])
    return eval_dir


def test_gate_suite_build_is_deterministic_frozen_and_verifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_dir = _fixture_eval_dir(tmp_path)
    monkeypatch.setattr(gate_suite, "TASKS", tuple((task, 10) for task, _ in gate_suite.TASKS))

    first = gate_suite.write_suite(
        eval_dir, tmp_path / "a", suite="deepspec", control_size=24, speed_size=32, verify_sources=False
    )
    second = gate_suite.write_suite(
        eval_dir, tmp_path / "b", suite="deepspec", control_size=24, speed_size=32, verify_sources=False
    )

    assert first == second
    for name in ("gate_suite.jsonl", "control_subset.jsonl", "speed_prompts.jsonl", "gate_suite_manifest.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    rows = bench_spec.read_jsonl(tmp_path / "a" / "gate_suite.jsonl")
    assert len(rows) == 90 and len({row["row_id"] for row in rows}) == 90
    humaneval = [row for row in rows if row["task"] == "humaneval"]
    assert humaneval and all(row["separate"] and not row["macro"] for row in humaneval)
    for subset in ("control_subset.jsonl", "speed_prompts.jsonl"):
        assert all(row["task"] != "humaneval" for row in bench_spec.read_jsonl(tmp_path / "a" / subset))
    assert first["subsets"]["control"]["rows"] == 24 and first["subsets"]["speed"]["rows"] == 32
    assert first["macro_tasks"] == [task for task, _ in gate_suite.TASKS if task != "humaneval"]
    assert all("messages" in row and len(row["messages"]) == 1 for row in rows)
    # DeepSpec is single-turn: every row evaluates its first turn only.
    assert all(row["turns"] == [row["messages"][0]["content"]] for row in rows)
    assert first["suite"] == "deepspec" and first["multi_turn"] is False
    assert first["request"]["first_turn_only"] is True and first["request"]["turns"] == "first"
    assert (
        first["source"]["repo"] == gate_suite.DEEPSPEC_REPO and first["source"]["commit"] == gate_suite.DEEPSPEC_COMMIT
    )

    # Rebuilding in place is idempotent; any drift refuses to overwrite the frozen files.
    gate_suite.write_suite(
        eval_dir, tmp_path / "a", suite="deepspec", control_size=24, speed_size=32, verify_sources=False
    )
    with pytest.raises(gate_suite.GateSuiteError, match="frozen"):
        gate_suite.write_suite(
            eval_dir, tmp_path / "a", suite="deepspec", control_size=20, speed_size=32, verify_sources=False
        )
    assert gate_suite.verify_suite(tmp_path / "a")["status"] == "pass"
    suite = tmp_path / "b" / "gate_suite.jsonl"
    suite.write_text(suite.read_text().replace("question 1", "question one", 1))
    assert gate_suite.verify_suite(tmp_path / "b")["status"] == "fail"


def test_gate_suite_fetch_verifies_pins_and_refuses_source_tree(tmp_path: Path) -> None:
    source = _fixture_eval_dir(tmp_path)
    with pytest.raises(gate_suite.GateSuiteError, match="sha256"):
        gate_suite.fetch_sources(tmp_path / "out", suite="deepspec", source_dir=source)
    assert not list((tmp_path / "out").glob("*.partial"))
    with pytest.raises(gate_suite.GateSuiteError, match="packaged assets"):
        gate_suite.write_suite(source, _SCRIPTS / "gate", suite="deepspec", verify_sources=False)
    assert not (_SCRIPTS / "gate").exists()


# Spec-Bench fixture: the real file's shape (13 categories, ids from 81, MT-bench rows two-turn), fewer rows.
_SPEC_BENCH_FIXTURE = [
    *(("writing", 2), ("roleplay", 2), ("reasoning", 2), ("math", 2)),
    *(("coding", 2), ("extraction", 2), ("stem", 2), ("humanities", 2)),
    *(("translation", 1), ("summarization", 1), ("qa", 1), ("math_reasoning", 1), ("rag", 1)),
]


def _spec_bench_dir(root: Path, *, per_category: int = 3) -> Path:
    eval_dir = root / "spec-bench"
    eval_dir.mkdir(parents=True)
    rows, question_id = [], 81
    for category, turns in _SPEC_BENCH_FIXTURE:
        for index in range(per_category):
            row = {
                "question_id": question_id,
                "category": category,
                "turns": [f"{category} {index} turn {turn}" for turn in range(turns)],
            }
            if category == "translation":
                row["reference"] = ["a reference"]
            rows.append(row)
            question_id += 1
    (eval_dir / "question.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return eval_dir


def test_suite_registry_pins_spec_bench_and_deepspec() -> None:
    assert sorted(gate_suite.SUITES) == ["deepspec", "spec-bench"] and gate_suite.DEFAULT_SUITE == "spec-bench"
    spec = gate_suite.SUITES["spec-bench"]
    assert (spec.repo, spec.commit) == ("hemingkx/Spec-Bench", "fd2c1cd7d2201ef71db4c5f4e455008f017967bf")
    (source,) = spec.files
    assert source.path == "data/spec_bench/question.jsonl" and source.name == "question.jsonl"
    assert source.sha256 == "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04" and source.rows == 480
    assert spec.multi_turn and not spec.separate_tasks and spec.total_rows == 480
    assert set(gate_suite.SPEC_BENCH_TASKS.values()) == {
        "mt_bench",
        "translation",
        "summarization",
        "qa",
        "math_reasoning",
        "rag",
    }
    deepspec = gate_suite.SUITES["deepspec"]
    assert not deepspec.multi_turn and deepspec.separate_tasks == {"humaneval"} and deepspec.total_rows == 3030
    assert [source.name for source in deepspec.files] == [f"{task}.jsonl" for task, _ in gate_suite.TASKS]
    with pytest.raises(gate_suite.GateSuiteError, match="unknown suite"):
        gate_suite.suite_spec("mt-bench")


def test_spec_bench_build_groups_mt_bench_keeps_turns_and_single_turn_subsets(tmp_path: Path) -> None:
    eval_dir = _spec_bench_dir(tmp_path)

    manifest = gate_suite.write_suite(
        eval_dir, tmp_path / "gate", suite="spec-bench", control_size=12, speed_size=18, verify_sources=False
    )

    rows = bench_spec.read_jsonl(tmp_path / "gate" / "gate_suite.jsonl")
    assert len(rows) == 39 and manifest["total_rows"] == 39
    assert [task["task"] for task in manifest["tasks"]] == [
        "mt_bench",
        "translation",
        "summarization",
        "qa",
        "math_reasoning",
        "rag",
    ]
    assert {task["task"]: task["rows"] for task in manifest["tasks"]}["mt_bench"] == 24
    assert {task["task"]: task["max_turns"] for task in manifest["tasks"]} == {
        "mt_bench": 2,
        "translation": 1,
        "summarization": 1,
        "qa": 1,
        "math_reasoning": 1,
        "rag": 1,
    }
    first = rows[0]
    assert first["row_id"] == "mt_bench/00081" and first["task"] == "mt_bench"
    assert first["turns"] == ["writing 0 turn 0", "writing 0 turn 1"]
    assert first["messages"] == [{"role": "user", "content": "writing 0 turn 0"}]
    assert rows[-1]["row_id"] == "rag/00119" and rows[-1]["turns"] == ["rag 2 turn 0"]
    assert manifest["suite"] == "spec-bench" and manifest["multi_turn"] is True
    assert manifest["request"]["turns"] == "all" and manifest["request"]["first_turn_only"] is False
    assert manifest["separate_tasks"] == [] and len(manifest["macro_tasks"]) == 6
    assert manifest["source"]["files"] == {
        "data/spec_bench/question.jsonl": bench_spec.sha256_file(eval_dir / "question.jsonl")
    }
    # The control and speed subsets are stratified over the six tasks and single-turn.
    for name, total in (("control_subset.jsonl", 12), ("speed_prompts.jsonl", 18)):
        subset = bench_spec.read_jsonl(tmp_path / "gate" / name)
        assert len(subset) == total and {row["task"] for row in subset} == {task["task"] for task in manifest["tasks"]}
        assert all(row["turns"] == [row["messages"][0]["content"]] for row in subset)
    assert gate_suite.verify_suite(tmp_path / "gate")["status"] == "pass"
    # A changed second turn is caught: rows_sha256 covers every turn of a multi-turn row.
    suite = tmp_path / "gate" / "gate_suite.jsonl"
    suite.write_text(suite.read_text().replace("writing 0 turn 1", "writing 0 turn one", 1))
    assert gate_suite.verify_suite(tmp_path / "gate")["status"] == "fail"


def test_spec_bench_refuses_a_file_that_is_not_the_pinned_one(tmp_path: Path) -> None:
    eval_dir = _spec_bench_dir(tmp_path)
    with pytest.raises(gate_suite.GateSuiteError, match="sha256 mismatch"):
        gate_suite.build_suite(eval_dir, suite="spec-bench")
    with pytest.raises(gate_suite.GateSuiteError, match="sha256"):
        gate_suite.fetch_sources(tmp_path / "out", suite="spec-bench", source_dir=eval_dir)
    assert not (tmp_path / "out" / "question.jsonl").exists()
    assert not list((tmp_path / "out").glob("*.partial"))
    bad = eval_dir / "question.jsonl"
    bad.write_text(bad.read_text().replace('"category": "qa"', '"category": "trivia"', 1))
    with pytest.raises(gate_suite.GateSuiteError, match="unknown category"):
        gate_suite.build_suite(eval_dir, suite="spec-bench", verify_sources=False)


def test_fetch_cli_defaults_to_spec_bench(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    eval_dir = _spec_bench_dir(tmp_path)
    assert gate_suite.main(["fetch", "--out-dir", str(tmp_path / "out"), "--source-dir", str(eval_dir)]) == 1
    result = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert result["status"] == "failed" and "question.jsonl" in result["error"]


@pytest.mark.skipif(not os.environ.get("QSD_DEEPSPEC_EVAL_DIR"), reason="QSD_DEEPSPEC_EVAL_DIR not set")
def test_real_deepspec_gate_suite(tmp_path: Path) -> None:
    source = Path(os.environ["QSD_DEEPSPEC_EVAL_DIR"])
    gate_suite.fetch_sources(tmp_path / "eval", suite="deepspec", source_dir=source)

    manifest = gate_suite.write_suite(tmp_path / "eval", tmp_path / "gate", suite="deepspec")

    assert manifest["total_rows"] == 3030
    assert {task["task"]: task["rows"] for task in manifest["tasks"]} == dict(gate_suite.TASKS)
    assert manifest["subsets"]["control"]["rows"] == 300 and manifest["subsets"]["speed"]["rows"] == 320
    # Independent re-implementation of DeepSpec eval.py / base_evaluator.run_dataset.
    expected = []
    for task, cap in gate_suite.TASKS:
        rows = []
        with (source / f"{task}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line.strip())["turns"][0])
        if len(rows) > cap:
            rng = random.Random(980406)
            rng.shuffle(rows)
            rows = rows[:cap]
        expected += [(task, prompt) for prompt in rows]
    built = [
        (row["task"], row["messages"][0]["content"])
        for row in bench_spec.read_jsonl(tmp_path / "gate" / "gate_suite.jsonl")
    ]
    assert built == expected
    assert gate_suite.verify_suite(tmp_path / "gate")["status"] == "pass"


# ── gsm8k_eval ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so the answer is \\boxed{18}.", Fraction(18)),
        ("\\boxed{\\$1,234.50}", Fraction("1234.5")),
        ("first \\boxed{3} then \\boxed{\\frac{7}{2}}", Fraction(7, 2)),
        ("\\boxed{-\\dfrac{1}{4}}", Fraction(-1, 4)),
        ("\\boxed{50\\%}", Fraction(50)),
        ("\\boxed{18 \\text{ dollars}}", Fraction(18)),
        ("\\boxed{x = 42}", Fraction(42)),
        ("\\boxed{\u221210}", Fraction(-10)),
        ("\\boxed{{12}}", Fraction(12)),
        ("\\fbox{7}", Fraction(7)),
        ("\\boxed{3/4}", Fraction(3, 4)),
        ("\\boxed{5:30}", None),
        ("\\boxed{}", None),
    ],
)
def test_gsm8k_answer_extraction(text: str, expected: Fraction | None) -> None:
    boxed = gsm8k_eval.extract_boxed(text)
    assert boxed is not None
    assert gsm8k_eval.parse_number(boxed) == expected


def test_gsm8k_grading_classes() -> None:
    def result(text: str, finish: str = "stop", error: str | None = None) -> Any:
        return bench_spec.RequestResult(
            row_id="0", status=200, error=error, finish_reason=finish, text=text, completion_tokens=10
        )

    assert gsm8k_eval.grade(Fraction(18), result("\\boxed{18}"))["class"] == "correct"
    assert gsm8k_eval.grade(Fraction(18), result("\\boxed{17}"))["class"] == "wrong"
    assert gsm8k_eval.grade(Fraction(18), result("it is 18"))["class"] == "no_box"
    assert gsm8k_eval.grade(Fraction(18), result("it is 1", "length"))["class"] == "truncated"
    assert gsm8k_eval.grade(Fraction(18), result("", error="HTTP 500"))["class"] == "error"
    lenient = gsm8k_eval.grade(Fraction(1800), result("we get 1,800 apples"))
    assert lenient["class"] == "no_box" and lenient["lenient_correct"] is True
    assert gsm8k_eval.extract_boxed("\\boxed{unbalanced") is None
    assert gsm8k_eval.parse_label("work\n#### 1,234") == Fraction(1234)


def test_mcnemar_is_exact() -> None:
    assert bench_spec.mcnemar_one_sided(7, 0) == 1 / 128
    assert bench_spec.mcnemar_one_sided(10, 2) == 79 / 4096
    assert bench_spec.mcnemar_one_sided(12, 4) == 2517 / 65536
    assert bench_spec.mcnemar_one_sided(0, 9) == 1.0
    assert bench_spec.mcnemar_one_sided(0, 0) == 1.0
    assert bench_spec.mcnemar_one_sided(3, 3) == 42 / 64
    # Exact tail for a large table matches the integer computation.
    tail = sum(math.comb(400, k) for k in range(220, 401))
    assert bench_spec.mcnemar_one_sided(220, 180) == float(Fraction(tail, 2**400))


@pytest.mark.parametrize(
    ("worse", "better", "verdict"),
    [
        (30, 10, "fail"),  # p = 1.1e-3, drop 1.52pp
        (14, 0, "fail"),  # p = 6.1e-5, drop 1.06pp
        (8, 0, "warn"),  # p = 3.9e-3 < 0.01 but drop 0.61pp <= 1.0pp
        (12, 4, "warn"),  # p = 0.038, drop 0.61pp
        (20, 10, "warn"),  # p = 0.049, drop 0.76pp
        (7, 2, "pass"),  # p = 0.090, drop 0.38pp
        (3, 1, "pass"),
        (10, 10, "pass"),
    ],
)
def test_paired_degradation_rules(worse: int, better: int, verdict: str) -> None:
    assert bench_spec.paired_degradation(worse, better, 1319)["verdict"] == verdict


def _gsm8k_records(classes: Sequence[str]) -> dict[tuple[int, int], dict[str, Any]]:
    return {
        (index, 0): {
            "index": index,
            "sample": 0,
            "class": klass,
            "correct": klass == "correct",
            "lenient_correct": klass == "correct",
        }
        for index, klass in enumerate(classes)
    }


def test_gsm8k_compare_verdicts() -> None:
    base = ["correct"] * 1200 + ["wrong"] * 119
    same = gsm8k_eval.compare_arms(_gsm8k_records(base), _gsm8k_records(base))
    assert same["verdict"] == "pass" and same["mcnemar"]["worse_only"] == 0

    worse = ["wrong"] * 40 + base[40:]
    degraded = gsm8k_eval.compare_arms(_gsm8k_records(base), _gsm8k_records(worse))
    assert degraded["verdict"] == "fail" and degraded["mcnemar"]["net_drop_pp"] > 1.0

    format_drift = ["no_box"] * 9 + base[9:]
    drift = gsm8k_eval.compare_arms(_gsm8k_records(base), _gsm8k_records(format_drift))
    assert drift["verdict"] == "warn" and drift["format"]["spec"] == 9

    spec_error = ["error"] + base[1:]
    assert gsm8k_eval.compare_arms(_gsm8k_records(base), _gsm8k_records(spec_error))["verdict"] == "fail"
    assert gsm8k_eval.compare_arms(_gsm8k_records(spec_error), _gsm8k_records(base))["verdict"] == "invalid"
    assert gsm8k_eval.compare_arms(_gsm8k_records(base[:-1]), _gsm8k_records(base))["verdict"] == "invalid"


def test_gsm8k_data_pin(tmp_path: Path) -> None:
    path = tmp_path / "gsm8k_test.jsonl"
    path.write_text(gsm8k_eval.canonical_jsonl([{"question": "1+1?", "answer": "2\n#### 2"}]), encoding="utf-8")
    with pytest.raises(gsm8k_eval.Gsm8kError, match="pinned"):
        gsm8k_eval.load_items(path)
    items = gsm8k_eval.load_items(path, verify=False)
    assert items == [{"index": 0, "question": "1+1?", "answer": "2\n#### 2", "label": Fraction(2)}]
    assert gsm8k_eval.prompt_for("Q?").endswith(
        "\nPlease reason step by step, and put your final answer within \\boxed{}."
    )
    assert gsm8k_eval.parquet_url("https://mirror.example/") == (
        "https://mirror.example/datasets/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/"
        "main/test-00000-of-00001.parquet"
    )


def test_gsm8k_fetch_discards_a_truncated_download_and_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def truncated(url: str, timeout: float) -> Any:
        calls.append(url)
        return io.BytesIO(b"half a parquet")

    monkeypatch.setattr(gsm8k_eval.urllib.request, "urlopen", truncated)
    out = tmp_path / "gsm8k"
    for attempt in (1, 2):
        with pytest.raises(gsm8k_eval.Gsm8kError, match="sha256"):
            gsm8k_eval.fetch(out)
        # The bad bytes never take the final name, so the next run downloads again instead of re-failing on them.
        assert sorted(p.name for p in out.iterdir()) == []
        assert len(calls) == attempt


# ── bench_spec: streaming timestamps ────────────────────────────────────────


def _sse(delta: Mapping[str, Any], finish: str | None = None) -> bytes:
    event = {"choices": [{"delta": dict(delta), "finish_reason": finish}]}
    return b"data: " + json.dumps(event).encode() + b"\n"


def _stream_with_clock(
    monkeypatch: pytest.MonkeyPatch, events: Sequence[tuple[float, bytes]], usage_tokens: int = 11
) -> Any:
    """Run ``stream_chat`` over scripted ``(clock_time, sse_line)`` events with a fake ``perf_counter``."""
    clock = {"t": 0.0}
    usage = b"data: " + json.dumps({"usage": {"completion_tokens": usage_tokens, "prompt_tokens": 5}}).encode() + b"\n"
    script = [*events, (events[-1][0], usage), (events[-1][0], b"data: [DONE]\n")]

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def __iter__(self) -> Iterator[bytes]:
            for when, line in script:
                clock["t"] = when
                yield line

    monkeypatch.setattr(bench_spec.time, "perf_counter", lambda: clock["t"])
    monkeypatch.setattr(bench_spec.urllib.request, "urlopen", lambda *a, **k: Response())
    return bench_spec.stream_chat("http://x", {}, "row", timeout=1.0)


def test_stream_ttft_ignores_a_role_only_first_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _stream_with_clock(
        monkeypatch,
        [
            (1.0, _sse({"role": "assistant"})),  # role chunk long before the first token
            (5.0, _sse({"content": "Hel"})),
            (6.0, _sse({"content": "lo"})),
            (7.0, _sse({}, finish="stop")),
        ],
    )
    assert result.ok and result.text == "Hello"
    assert result.ttft == 5.0  # the 4 s between role and first token is TTFT, not decode time
    assert result.tpot == (7.0 - 5.0) / 10


def test_stream_ttft_with_content_in_the_first_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _stream_with_clock(
        monkeypatch,
        [
            (2.0, _sse({"role": "assistant", "content": "Hi"})),
            (3.0, _sse({}, finish="stop")),
        ],
    )
    assert result.ttft == 2.0


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_stream_ttft_counts_reasoning_deltas(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    result = _stream_with_clock(
        monkeypatch,
        [
            (1.0, _sse({"role": "assistant"})),
            (3.0, _sse({field: "thinking"})),
            (9.0, _sse({"content": "answer"})),
            (10.0, _sse({}, finish="stop")),
        ],
    )
    assert result.ttft == 3.0


def test_script_pins_match_package_pins() -> None:
    """The container-side scripts cannot import quark, so their copies of the pins must agree."""
    pins = pytest.importorskip("quark.experimental.speculative_decoding.dflash_family.pins")
    assert validate_export.TORCHSPEC_COMMIT == pins.TORCHSPEC_COMMIT
    assert export_draft.TORCHSPEC_COMMIT == pins.TORCHSPEC_COMMIT
    assert gate_suite.DEEPSPEC_COMMIT == pins.DEEPSPEC_COMMIT
    assert pins.DEEPSPEC_REPO.rstrip("/").removesuffix(".git").endswith(gate_suite.DEEPSPEC_REPO)


@pytest.mark.skipif(not os.environ.get("QSD_GSM8K_JSONL"), reason="QSD_GSM8K_JSONL not set")
def test_real_gsm8k_test_set() -> None:
    items = gsm8k_eval.load_items(Path(os.environ["QSD_GSM8K_JSONL"]))

    assert len(items) == 1319
    assert all(item["label"].denominator == 1 for item in items)
    assert all(
        gsm8k_eval.parse_number(gsm8k_eval.extract_boxed(f"\\boxed{{{item['answer'].split('####')[-1].strip()}}}"))
        == item["label"]
        for item in items
    )
    deepspec = os.environ.get("QSD_DEEPSPEC_EVAL_DIR")
    if deepspec:
        turns = [
            json.loads(line)["turns"][0] for line in (Path(deepspec) / "gsm8k.jsonl").read_text().split("\n") if line
        ]
        assert [gsm8k_eval.prompt_for(item["question"]) for item in items] == turns


# ── bench_spec: Prometheus, windows, statistics ─────────────────────────────

_METRICS_TEMPLATE = """# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{{engine="0",model_name="{model}"}} {drafts0}
vllm:spec_decode_num_drafts_total{{engine="1",model_name="{model}"}} {drafts1}
vllm:spec_decode_num_drafts_created{{engine="0",model_name="{model}"}} 1.7e+09
vllm:spec_decode_num_drafts_total{{engine="0",model_name="other"}} 999.0
vllm:spec_decode_num_draft_tokens_total{{engine="0",model_name="{model}"}} {draft_tokens}
vllm:spec_decode_num_accepted_tokens_total{{engine="0",model_name="{model}"}} {accepted}
{per_pos}
vllm:num_preemptions_total{{engine="0",model_name="{model}"}} {preemptions}
vllm:num_requests_running{{engine="0",model_name="{model}"}} {running}
vllm:num_requests_waiting{{engine="0",model_name="{model}"}} 0.0
vllm:generation_tokens_total{{engine="0",model_name="{model}"}} {generation} 1700000000000
vllm:prompt_tokens_total{{engine="0",model_name="{model}"}} 100.0
vllm:kv_cache_usage_perc{{engine="0",model_name="{model}"}} 0.25
vllm:weird{{note="a \\"quoted\\" }} brace",model_name="{model}"}} NaN
process_cpu_seconds_total 12.5
"""


def metrics_text(
    *,
    drafts: Sequence[float],
    accepted: float,
    per_pos: Sequence[float],
    draft_tokens: float | None = None,
    preemptions: float = 0.0,
    running: float = 0.0,
    generation: float = 0.0,
    model: str = "qsd-run-spec",
) -> str:
    return _METRICS_TEMPLATE.format(
        model=model,
        drafts0=drafts[0],
        drafts1=drafts[1],
        draft_tokens=draft_tokens if draft_tokens is not None else 7 * sum(drafts),
        accepted=accepted,
        per_pos="\n".join(
            f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",model_name="{model}",position="{i}"}} {v}'
            for i, v in enumerate(per_pos)
        ),
        preemptions=preemptions,
        running=running,
        generation=generation,
    )


def test_parse_prometheus_text_sums_engines_and_filters_model() -> None:
    text = metrics_text(drafts=[10.0, 5.0], accepted=40.0, per_pos=[12, 9, 7, 5, 4, 2, 1])

    samples = bench_spec.parse_prometheus_text(text)
    weird = next(sample for sample in samples if sample.name == "vllm:weird")
    assert weird.label("note") == 'a "quoted" } brace' and math.isnan(weird.value)
    snapshot = bench_spec.snapshot_from_text(text, "qsd-run-spec")
    counters = bench_spec.read_counters(snapshot)
    assert counters["drafts"] == 15.0  # both engines, not the foreign model
    assert counters["per_pos"] == [12, 9, 7, 5, 4, 2, 1]
    assert counters["generation_tokens"] == 0.0 and counters["kv_cache_usage_perc"] == 0.25
    assert bench_spec.read_counters(bench_spec.snapshot_from_text(text))["drafts"] == 1014.0
    with pytest.raises(bench_spec.BenchError, match="foreign"):
        bench_spec.snapshot_from_text(text, "someone-else")
    with pytest.raises(bench_spec.BenchError):
        bench_spec.parse_prometheus_text('vllm:x{model_name="m" 1.0')


def _counters(text: str) -> dict[str, Any]:
    return bench_spec.read_counters(bench_spec.snapshot_from_text(text, "qsd-run-spec"))


def test_window_delta_metrics_and_assertions() -> None:
    before = _counters(metrics_text(drafts=[10, 0], accepted=30, per_pos=[9, 7, 5, 4, 3, 1, 1], generation=100))
    after = _counters(metrics_text(drafts=[60, 0], accepted=230, per_pos=[59, 50, 40, 32, 24, 15, 10], generation=430))
    delta = bench_spec.counter_delta(before, after)

    assert delta["drafts"] == 50 and delta["accepted"] == 200 and delta["draft_tokens"] == 350
    metrics = bench_spec.window_metrics(delta)
    assert metrics["al"] == 5.0 and metrics["acceptance_rate"] == pytest.approx(200 / 350)
    assert metrics["acceptance_rate_from_al"] == pytest.approx(4 / 7)
    assert metrics["per_position"][0] == 1.0 and metrics["conditional_per_position"][1] == pytest.approx(43 / 50)
    totals = {
        "num_spec_steps": 50,
        "num_draft_tokens": 350,
        "num_accepted_draft_tokens": 200,
        "missing": 0,
        "non_k_steps": 0,
    }
    assert bench_spec.check_window(delta, spec=True, request_totals=totals) == []

    def violations(**changes: Any) -> list[str]:
        mutated = {**delta, **{k: v for k, v in changes.items() if k in delta}}
        return bench_spec.check_window(
            mutated,
            spec=changes.get("spec", True),
            request_totals=changes.get("totals", totals),
            idle_before=changes.get("idle_before", True),
            idle_after=changes.get("idle_after", True),
            errors=changes.get("errors", 0),
        )

    assert any("Δdraft_tokens" in v for v in violations(draft_tokens=349))
    assert any("Σ Δper_pos" in v for v in violations(per_pos=[50, 43, 35, 28, 21, 14, 8]))
    assert any("preemptions" in v for v in violations(preemptions=1))
    assert any("outside" in v for v in violations(accepted=500, per_pos=[50] * 7))
    assert any("decreased" in v for v in violations(generation_tokens=-5))
    assert any("Prometheus" in v for v in violations(totals={**totals, "num_spec_steps": 49}))
    assert any("lacked" in v for v in violations(totals={**totals, "missing": 2}))
    assert any("drafted != 7" in v for v in violations(totals={**totals, "non_k_steps": 1}))
    assert any("not idle" in v for v in violations(idle_before=False))
    assert any("did not drain" in v for v in violations(idle_after=False))
    assert any("failed" in v for v in violations(errors=1))
    assert any("baseline arm" in v for v in violations(spec=False))
    zero = {key: (0 if key != "per_pos" else [0] * 7) for key in delta}
    assert any("no speculative steps" in v for v in bench_spec.check_window(zero, spec=True))
    assert bench_spec.check_window(zero, spec=False) == []


def test_bootstrap_is_seeded_and_brackets_the_point_estimate() -> None:
    rng = random.Random(1)
    per_task = {
        task: [(steps, rng.randint(0, 7 * steps)) for steps in (rng.randint(20, 60) for _ in range(40))]
        for task in ("gsm8k", "math500", "humaneval")
    }
    macro_tasks = ["gsm8k", "math500"]

    first = bench_spec.bootstrap_macro_al(per_task, macro_tasks, resamples=300, seed=7)
    again = bench_spec.bootstrap_macro_al(per_task, macro_tasks, resamples=300, seed=7)
    other = bench_spec.bootstrap_macro_al(per_task, macro_tasks, resamples=300, seed=8)

    assert first == again
    assert first["macro_ci"] != other["macro_ci"]
    point = {task: 1 + sum(a for _, a in rows) / sum(s for s, _ in rows) for task, rows in per_task.items()}
    low, high = first["macro_ci"]
    assert low < (point["gsm8k"] + point["math500"]) / 2 < high
    assert set(first["task_ci"]) == set(per_task)


def test_summarize_requests_request_level_metrics() -> None:
    def result(row: str, hist: list[int], completion: int, finish: str = "stop", text: str = "a b c d e") -> Any:
        steps = sum(hist)
        accepted = sum(j * c for j, c in enumerate(hist))
        spec = {
            "mean_acceptance_length": 1 + accepted / steps,
            "acceptance_histogram": hist,
            "num_spec_steps": steps,
            "num_accepted_draft_tokens": accepted,
            "num_draft_tokens": 7 * steps,
            "per_step_drafted": [7] * steps,
        }
        return bench_spec.RequestResult(
            row_id=row, status=200, finish_reason=finish, text=text, completion_tokens=completion, spec=spec
        )

    results = [
        result("a", [1, 0, 0, 0, 0, 0, 0, 1], completion=10),
        result("b", [0, 0, 2, 0, 0, 0, 0, 0], completion=7, finish="length", text="x y z w x y z w"),
        bench_spec.RequestResult(row_id="c", error="HTTP 500"),
    ]
    summary = bench_spec.summarize_requests(results)

    assert summary["errors"] == 1 and summary["requests"] == 3
    assert summary["acceptance_histogram"] == [1, 0, 2, 0, 0, 0, 0, 1]
    assert summary["totals"] == {
        "num_spec_steps": 4,
        "num_draft_tokens": 28,
        "num_accepted_draft_tokens": 11,
        "missing": 0,
        "non_k_steps": 0,
    }
    assert summary["request_mean_al"] == pytest.approx((4.5 + 3.0) / 2)
    assert summary["delivered_al"] == pytest.approx((9 + 6) / 4)
    assert summary["per_position_from_histogram"][0] == pytest.approx(3 / 4)
    assert summary["per_position_from_histogram"][2] == pytest.approx(1 / 4)
    assert summary["truncation_rate"] == 0.5
    assert summary["repeated_4gram_rate_mean"] == pytest.approx((0 + 0.2) / 2)


def test_chat_payload_contract() -> None:
    sampling = bench_spec.Sampling()
    payload = bench_spec.chat_payload("m", [{"role": "user", "content": "hi"}], sampling, 2048, stream=True, seed=3)

    assert payload["temperature"] == 0.0 and payload["top_p"] == 1.0 and payload["top_k"] == -1
    assert payload["min_p"] == 0.0 and payload["n"] == 1 and payload["max_tokens"] == 2048
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert payload["stream_options"] == {"include_usage": True}
    assert "seed" not in payload  # greedy requests need no seed
    assert not {"logit_bias", "ignore_eos", "logprobs"} & set(payload)
    sampled = bench_spec.chat_payload(
        "m", [{"role": "user", "content": "hi"}], bench_spec.Sampling(0.7, 0.8, 20, 0.0), 16, seed=5, top_logprobs=5
    )
    assert sampled["seed"] == 5 and sampled["top_logprobs"] == 5 and sampled["return_tokens_as_token_ids"] is True
    with pytest.raises(bench_spec.BenchError, match="min_p"):
        bench_spec.Sampling(min_p=0.05)
    with pytest.raises(bench_spec.BenchError, match="system"):
        bench_spec.chat_payload("m", [{"role": "system", "content": "x"}], sampling, 8)


def _trace(
    ids: Sequence[int], *, tops: Mapping[int, Sequence[tuple[int, float]]] | None = None, **extra: Any
) -> dict[str, Any]:
    top = [list(map(list, (tops or {}).get(i, [(token, -0.1)]))) for i, token in enumerate(ids)]
    return {"ids": list(ids), "lp": [-0.1] * len(ids), "top": top, "error": None, "finish_reason": "stop", **extra}


def test_first_divergence_margins() -> None:
    reference = _trace([1, 2, 3, 151645], tops={2: [(3, -0.1), (9, -0.4), (8, -2.0)]})

    assert bench_spec.first_divergence(reference, _trace([1, 2, 3, 151645])) is None
    near_tie = bench_spec.first_divergence(reference, _trace([1, 2, 9, 4, 151645]))
    assert near_tie["index"] == 2 and near_tie["in_ref_topk"] is True
    assert near_tie["margin"] == pytest.approx(0.3)
    wide = bench_spec.first_divergence(reference, _trace([1, 2, 8, 151645]))
    assert wide["margin"] == pytest.approx(1.9)
    outside = bench_spec.first_divergence(reference, _trace([1, 2, 7]))
    assert outside["in_ref_topk"] is False and outside["margin"] is None
    # Without echoed EOS ids, a shorter candidate stopped where the reference continued.
    longer = _trace([1, 2, 3, 5], tops={3: [(5, -0.1), (151645, -0.4)]})
    stopped = bench_spec.first_divergence(longer, _trace([1, 2, 3]))
    assert stopped["kind"] == "other_stopped" and stopped["margin"] == pytest.approx(0.3)
    ref_stopped = bench_spec.first_divergence(_trace([1, 2]), _trace([1, 2, 3]))
    assert ref_stopped["kind"] == "reference_stopped" and ref_stopped["margin"] is None


def test_first_divergence_uses_the_targets_stop_tokens() -> None:
    # Qwen3 stops on <|im_end|> 151645 / <|endoftext|> 151643, Qwen3.8-27B on 248046 / 248044; the default knows both.
    longer = _trace([1, 2, 3, 5], tops={3: [(5, -0.1), (248046, -0.4)]})
    default = bench_spec.first_divergence(longer, _trace([1, 2, 3]))
    assert default["kind"] == "other_stopped" and default["margin"] == pytest.approx(0.3)
    qwen3_only = bench_spec.first_divergence(longer, _trace([1, 2, 3]), (151645, 151643))
    assert qwen3_only["kind"] == "other_stopped" and qwen3_only["margin"] is None
    qwen3_8 = bench_spec.first_divergence(longer, _trace([1, 2, 3]), (248046, 248044))
    assert qwen3_8["margin"] == pytest.approx(0.3)
    parser = bench_spec.build_parser()
    argv = ["correctness-check", "--reference", "r", "--spec", "s"]
    assert parser.parse_args(argv).eos_token_ids == bench_spec.QWEN3_EOS_TOKEN_IDS
    assert parser.parse_args([*argv, "--eos-token-ids", "248046,248044"]).eos_token_ids == (248046, 248044)


def test_correctness_verdict_rules() -> None:
    reference = {f"r{i}": _trace([1, 2, 3, i], tops={2: [(3, -0.1), (9, -0.2), (8, -1.5)]}) for i in range(20)}
    restart = dict(reference)
    restart["r0"] = _trace([1, 2, 9, 0])
    clean_spec = dict(reference)
    clean_spec["r1"] = _trace([1, 2, 9, 1])

    floor = bench_spec.compare_traces(reference, restart)
    assert floor["diverged"] == 1 and floor["margin_p95"] == pytest.approx(0.1)
    ok = bench_spec.correctness_verdict(floor, {"spec": bench_spec.compare_traces(reference, clean_spec)})
    assert ok["status"] == "pass", ok

    wide = dict(reference)
    wide["r2"] = _trace([1, 2, 8, 2])
    verdict = bench_spec.correctness_verdict(floor, {"spec": bench_spec.compare_traces(reference, wide)})
    assert verdict["status"] == "fail" and "margin > 1.0" in verdict["failures"][0]

    outside = dict(reference)
    outside["r3"] = _trace([1, 2, 77, 3])
    verdict = bench_spec.correctness_verdict(floor, {"spec": bench_spec.compare_traces(reference, outside)})
    assert any("top-5" in failure for failure in verdict["failures"])

    errored = dict(clean_spec)
    errored["r4"] = {**reference["r4"], "error": "2 NaN/missing logprob value(s)"}
    assert (
        bench_spec.correctness_verdict(floor, {"s": bench_spec.compare_traces(reference, errored)})["status"] == "fail"
    )

    many = {key: (_trace([1, 2, 9, 5]) if key < "r5" else value) for key, value in reference.items()}
    noisy = bench_spec.correctness_verdict(floor, {"spec": bench_spec.compare_traces(reference, many)})
    assert noisy["status"] == "pass"  # same 0.1-nat margins as the restart floor
    tight_floor = {**floor, "margin_p95": 0.01}
    warned = bench_spec.correctness_verdict(tight_floor, {"spec": bench_spec.compare_traces(reference, many)})
    assert warned["status"] == "warn" and "baseline floor" in warned["warnings"][0]


def _window(
    arm: str, round_number: int, concurrency: int, tpots: Sequence[float], throughput: float, **extra: Any
) -> dict[str, Any]:
    return {
        "schema": bench_spec.SCHEMA_SPEED_WINDOW,
        "arm": arm,
        "round": round_number,
        "concurrency": concurrency,
        "prompts": {"sha256": "p"},
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0},
        "max_tokens": 1024,
        "throughput_tokens_per_second": throughput,
        "valid": extra.pop("valid", True),
        "window": {"violations": extra.pop("violations", [])},
        "al": extra.pop("al", 4.5 if arm == "spec" else None),
        "requests": [
            {"row_id": str(i), "error": None, "tpot": tpot, "ttft": 0.05, "e2e": 0.05 + tpot * 99, "text_sha256": "t"}
            for i, tpot in enumerate(tpots)
        ],
    }


def test_speed_compare_statistics_noise_band_and_decisions() -> None:
    base = [_window("baseline", r, 1, [0.0030, 0.0028, 0.0032], 340.0) for r in range(1, 4)]
    spec = [_window("spec", r, 1, [0.0015, 0.0020, 0.0016], 800.0) for r in range(1, 4)]
    aa_a = [_window("baseline", r, 1, [0.0030, 0.0028, 0.0032], 340.0) for r in range(1, 3)]
    aa_b = [_window("baseline", r, 1, [0.0031, 0.0027, 0.0032], 338.0) for r in range(1, 3)]

    result = bench_spec.compare_speed(base, spec, threshold=1.30, min_rounds=3, aa_first=aa_a, aa_second=aa_b)
    assert result["statistic"] == "median_tpot_ratio"
    assert result["median_speedup"] == pytest.approx(
        statistics_median([0.0030 / 0.0015, 0.0028 / 0.0020, 0.0032 / 0.0016])
    )
    assert result["decision"] == "pass" and result["aa"]["sigma"] is not None
    assert result["rounds"][0]["rho"] == pytest.approx(4.5 / result["rounds"][0]["speedup"])

    c8_base = [_window("baseline", r, 8, [0.004], 1800.0) for r in range(1, 6)]
    c8_spec = [
        _window("spec", r, 8, [0.002], tp) for r, tp in zip(range(1, 6), (1950, 1960, 1940, 1955, 1945), strict=True)
    ]
    aa8_a = [_window("baseline", r, 8, [0.004], 1800.0) for r in range(1, 4)]
    aa8_b = [
        _window("baseline", r, 8, [0.004], tp) for r, tp in zip(range(1, 4), (1750.0, 1850.0, 1790.0), strict=True)
    ]
    c8 = bench_spec.compare_speed(c8_base, c8_spec, threshold=1.10, min_rounds=5, aa_first=aa8_a, aa_second=aa8_b)
    assert c8["statistic"] == "throughput_ratio" and c8["median_speedup"] == pytest.approx(1950 / 1800)
    assert c8["decision"] == "inconclusive"  # 1.083 is within 2 sigma (~0.04) below 1.10
    assert bench_spec.compare_speed(c8_base, c8_spec, threshold=1.10, min_rounds=5)["decision"] == "incomplete"
    assert bench_spec.compare_speed(c8_base[:3], c8_spec[:3], threshold=1.0, min_rounds=5)["decision"] == "incomplete"
    assert bench_spec.speed_decision(1.0, 1.10, 0.01) == "fail"
    assert bench_spec.speed_decision(1.2, 1.10, None) == "pass"
    broken = [*c8_spec[:4], _window("spec", 5, 8, [0.002], 1950, valid=False, violations=["Δpreemptions=1 != 0"])]
    assert bench_spec.compare_speed(c8_base, broken, threshold=1.10, min_rounds=5)["decision"] == "invalid"
    with pytest.raises(bench_spec.BenchError, match="rounds"):
        bench_spec.compare_speed(c8_base, c8_spec[:4], threshold=1.1, min_rounds=5)
    with pytest.raises(bench_spec.BenchError, match="concurrency"):
        bench_spec.compare_speed(base, c8_spec[:3], threshold=1.1, min_rounds=3)
    assert bench_spec.noise_sigma([1.01, 0.99]) == pytest.approx(0.01)


def statistics_median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


# ── bench_spec: Gate Spec + aggregate ───────────────────────────────────────


def _suite_manifest() -> dict[str, Any]:
    return {
        "suite": "deepspec",
        "multi_turn": False,
        "source": {"repo": "deepseek-ai/DeepSpec", "commit": "005e03b81cec38b7da6399833d609ee89a2587f2", "files": {}},
        "request": {"first_turn_only": True, "turns": "first"},
        "seed": 980406,
        "total_rows": 3030,
        "macro_tasks": ["gsm8k", "math500"],
        "separate_tasks": ["humaneval"],
        "tasks": [
            {"task": "gsm8k", "rows": 500, "rows_sha256": "a", "row_ids_sha256": "b", "macro": True, "separate": False},
            {
                "task": "math500",
                "rows": 500,
                "rows_sha256": "c",
                "row_ids_sha256": "d",
                "macro": True,
                "separate": False,
            },
            {
                "task": "humaneval",
                "rows": 164,
                "rows_sha256": "e",
                "row_ids_sha256": "f",
                "macro": False,
                "separate": True,
            },
        ],
        "files": {"gate_suite.jsonl": {"sha256": "suite-sha"}},
        "subsets": {
            "control": {"file": "control_subset.jsonl", "rows": 300, "sha256": "control-sha"},
            "speed": {"file": "speed_prompts.jsonl", "rows": 320, "sha256": "speed-sha"},
        },
    }


def test_gate_spec_reports_al_and_keeps_the_c_and_s_gates() -> None:
    dspark = bench_spec.build_gate_spec(
        method="dspark", suite_manifest=_suite_manifest(), suite_manifest_sha256="m", control_al_reference=5.1
    )
    assert "q" not in dspark["thresholds"] and dspark["aggregation"]["verdict"] == "report_only"
    assert "task_floor_min_rows" not in dspark["aggregation"]
    assert dspark["control"]["tolerance"] == 0.03 and dspark["control"]["subset_sha256"] == "control-sha"
    assert dspark["control"]["al_reference"] == 5.1
    assert dspark["suite"]["name"] == "deepspec" and dspark["suite"]["multi_turn"] is False
    assert dspark["suite"]["source"]["repo"] == "deepseek-ai/DeepSpec" and "deepspec" not in dspark["suite"]
    assert dspark["request"]["first_turn_only"] is True and dspark["request"]["turns"] == "first"
    dflash2 = bench_spec.build_gate_spec(method="dflash2", suite_manifest=_suite_manifest(), suite_manifest_sha256="m")
    assert dflash2["control"] is None and "q" not in dflash2["thresholds"]
    assert dflash2["speculative"] == {
        "vllm_method": "dflash",
        "num_speculative_tokens": 7,
        "draft_attention_backend": "TRITON_ATTN",
        "prefix_caching": False,
        "rejection_sample_method": "standard",
        "adaptive_verification": False,
    }
    assert dflash2["thresholds"]["s"]["1"] == {"min_speedup": 1.3, "min_rounds": 3, "recommended": 1.35}
    assert dflash2["thresholds"]["c"]["errors"] == 0
    with pytest.raises(bench_spec.BenchError, match="no comparable public K=7 control"):
        bench_spec.build_gate_spec(
            method="dflash2", suite_manifest=_suite_manifest(), suite_manifest_sha256="m", control_al_reference=5.0
        )
    with pytest.raises(bench_spec.BenchError, match="unknown method"):
        bench_spec.build_gate_spec(method="eagle3", suite_manifest=_suite_manifest(), suite_manifest_sha256="m")


def test_a_multi_turn_suite_is_recorded_in_the_gate_spec() -> None:
    manifest = {**_suite_manifest(), "suite": "spec-bench", "multi_turn": True, "request": {"turns": "all"}}
    manifest["request"]["first_turn_only"] = False
    spec = bench_spec.build_gate_spec(method="dspark", suite_manifest=manifest, suite_manifest_sha256="m")
    assert spec["suite"]["multi_turn"] is True and spec["control"] is None
    assert spec["request"]["first_turn_only"] is False and spec["request"]["turns"] == "all"


def _quality(
    tasks: Mapping[str, float],
    *,
    prompts: str = "suite-sha",
    rows: int = 3030,
    valid: bool = True,
    concurrency: int = 16,
    multi_turn: bool = False,
) -> dict[str, Any]:
    return {
        "schema": bench_spec.SCHEMA_QUALITY,
        "multi_turn": multi_turn,
        "prompts": {"sha256": prompts, "rows": rows},
        "sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0},
        "max_tokens": 2048,
        "num_spec_tokens": 7,
        "concurrency": concurrency,
        "valid": valid,
        "violations": [] if valid else ["gsm8k: Δpreemptions=1 != 0"],
        "errors": 0,
        "macro": {
            "tasks": [t for t in tasks if t != "humaneval"],
            "al": sum(v for t, v in tasks.items() if t != "humaneval") / len([t for t in tasks if t != "humaneval"]),
            "bootstrap": {"macro_ci": [4.0, 5.0]},
        },
        "separate": {t: v for t, v in tasks.items() if t == "humaneval"},
        "tasks": {
            task: {
                "pooled_al": al,
                "rows": 500,
                "macro": task != "humaneval",
                "per_position": [0.8] * 7,
                "bootstrap_ci": None,
                "requests": {"request_mean_al": al + 0.3, "delivered_al": al - 0.01},
            }
            for task, al in tasks.items()
        },
    }


def _speed(concurrency: int, median: float, decision: str, threshold: float) -> dict[str, Any]:
    return {
        "concurrency": concurrency,
        "decision": decision,
        "threshold": threshold,
        "median_speedup": median,
        "min_speedup": median - 0.01,
        "max_speedup": median + 0.01,
        "aa": {"sigma": 0.01},
        "rounds": [{}] * 5,
        "median_ttft_ratio": 0.9,
    }


def test_aggregate_report_section_verdicts() -> None:
    spec = bench_spec.build_gate_spec(
        method="dspark", suite_manifest=_suite_manifest(), suite_manifest_sha256="m", control_al_reference=5.0
    )
    quality = _quality({"gsm8k": 5.0, "math500": 4.0, "humaneval": 9.0})
    control = _quality({"gsm8k": 5.1, "math500": 4.95}, prompts="control-sha")
    correctness = {"status": "pass", "failures": [], "warnings": []}
    gsm8k = {"verdict": "pass", "accuracy": {"spec": 0.9}, "mcnemar": {}, "format": {}}
    speed = [_speed(1, 2.1, "pass", 1.3), _speed(8, 1.8, "pass", 1.1), _speed(32, 1.05, "pass", 1.0)]

    section = bench_spec.aggregate(
        spec, "spec-sha", quality=quality, control=control, correctness=correctness, gsm8k=gsm8k, speed=speed
    )
    assert section["schema"] == "dflash_family_report_v1"
    assert section["q"]["al_macro"] == 4.5 and "threshold" not in section["q"]  # HumanEval excluded
    assert "task_diagnostic_floor_candidates" not in section["q"] and section["q"]["separate"] == {"humaneval": 9.0}
    assert section["q"]["acceptance_rate_derived"] == pytest.approx(0.5)
    assert section["overall"] == {"q": "reported", "c": "pass", "s": "pass"}
    assert section["session"]["valid"] and section["session"]["control"]["deviation"] == pytest.approx(0.005)

    # AL is reported however low it is: no pass/fail on Q.
    low = bench_spec.aggregate(spec, "x", quality=_quality({"gsm8k": 1.2, "math500": 1.1}), control=control)
    assert low["q"]["status"] == "reported" and low["q"]["al_macro"] == pytest.approx(1.15)
    assert low["c"]["status"] == "incomplete" and low["s"]["status"] == "incomplete"
    turns = bench_spec.aggregate(
        spec, "x", quality=_quality({"gsm8k": 5.0, "math500": 4.0}, multi_turn=True), control=control
    )
    assert turns["q"]["status"] == "invalid" and "turns differ" in turns["q"]["problems"][0]
    drifted = bench_spec.aggregate(
        spec, "x", quality=quality, control=_quality({"gsm8k": 4.6, "math500": 4.6}, prompts="control-sha")
    )
    assert drifted["session"]["valid"] is False and set(drifted["overall"].values()) == {"invalid_session"}
    protocol = bench_spec.aggregate(
        spec, "x", quality=_quality({"gsm8k": 5.0, "math500": 5.0}, concurrency=8), control=control
    )
    assert protocol["q"]["status"] == "invalid"
    invalid = bench_spec.aggregate(
        spec, "x", quality=_quality({"gsm8k": 5, "math500": 5}, valid=False), control=control
    )
    assert invalid["q"]["status"] == "invalid"
    limited = bench_spec.aggregate(spec, "x", quality=_quality({"gsm8k": 5, "math500": 5}, rows=300), control=control)
    assert limited["q"]["status"] == "invalid" and "300 of 3030" in limited["q"]["problems"][0]
    c_fail = bench_spec.aggregate(
        spec,
        "x",
        quality=quality,
        control=control,
        correctness={"status": "fail", "failures": ["margin"], "warnings": []},
        gsm8k=gsm8k,
    )
    assert c_fail["c"]["status"] == "fail"
    s_mixed = bench_spec.aggregate(
        spec,
        "x",
        control=control,
        speed=[_speed(1, 1.4, "pass", 1.3), _speed(8, 1.09, "inconclusive", 1.1), _speed(32, 0.9, "fail", 1.0)],
    )
    assert s_mixed["s"]["status"] == "fail"
    demoted = bench_spec.build_gate_spec(
        method="dflash2", suite_manifest=_suite_manifest(), suite_manifest_sha256="m", c32_report_only="user approved"
    )
    multi = bench_spec.build_gate_spec(
        method="dflash2",
        suite_manifest={**_suite_manifest(), "multi_turn": True, "request": {"turns": "all", "first_turn_only": False}},
        suite_manifest_sha256="m",
    )
    reported = bench_spec.aggregate(multi, "x", quality=_quality({"gsm8k": 5.0, "math500": 4.0}, multi_turn=True))
    assert reported["q"]["status"] == "reported" and reported["overall"]["q"] == "reported"
    s_report_only = bench_spec.aggregate(
        demoted,
        "x",
        speed=[_speed(1, 1.4, "pass", 1.3), _speed(8, 1.09, "inconclusive", 1.1), _speed(32, 0.9, "fail", 1.0)],
    )
    assert s_report_only["s"]["status"] == "inconclusive"
    assert s_report_only["s"]["items"]["32"]["decision"] == "report_only"
    invariance = [
        {**_quality({"gsm8k": 5.0, "math500": 4.0}, prompts="speed-sha"), "concurrency": 1},
        {**_quality({"gsm8k": 4.9, "math500": 4.0}, prompts="speed-sha"), "concurrency": 8},
        {**_quality({"gsm8k": 4.0, "math500": 3.6}, prompts="speed-sha"), "concurrency": 32},
    ]
    li = bench_spec.aggregate(demoted, "x", load_invariance=invariance)["c"]["items"]["load_invariance"]
    assert li["status"] == "warn" and li["ratio_to_c1"]["8"] == pytest.approx(4.45 / 4.5)
    # A load-invariance window that failed its assertions (here: a preemption) is void, never compared ...
    voided = [*invariance[:2], {**invariance[2], "valid": False, "violations": ["gsm8k: Δpreemptions=1 != 0"]}]
    li = bench_spec.aggregate(demoted, "x", load_invariance=voided)["c"]["items"]["load_invariance"]
    assert li["status"] == "invalid" and "preemptions" in li["invalid_windows"][0]
    # ... a window on another prompt set is void too, and a failed request under load fails C.
    other = [*invariance[:2], {**invariance[2], "prompts": {"sha256": "suite-sha", "rows": 3030}}]
    assert bench_spec.aggregate(demoted, "x", load_invariance=other)["c"]["items"]["load_invariance"]["status"] == (
        "invalid"
    )
    erred = [*invariance[:2], {**invariance[2], "errors": 2}]
    assert bench_spec.aggregate(demoted, "x", load_invariance=erred)["c"]["status"] == "fail"
    report_only = bench_spec.aggregate(
        demoted,
        "x",
        report_only={
            "qwen3_recommended_al": {**_quality({"gsm8k": 4.1, "math500": 3.9}), "sampling": {"temperature": 0.7}},
            "qwen3_recommended_c1": {
                **_speed(1, 1.5, "pass", 1.3),
                "schema": bench_spec.SCHEMA_SPEED,
                "sampling": {"temperature": 0.7},
            },
        },
    )["report_only"]
    assert report_only["qwen3_recommended_al"]["al_macro"] == pytest.approx(4.0)
    assert report_only["qwen3_recommended_c1"] == {
        "kind": "speed",
        "concurrency": 1,
        "sampling": {"temperature": 0.7},
        "median_speedup": 1.5,
        "min_speedup": 1.49,
        "max_speedup": 1.51,
        "decision": "pass",
    }
    with pytest.raises(bench_spec.BenchError, match="report-only"):
        bench_spec.aggregate(demoted, "x", report_only={"bad": {"schema": "other"}})


def test_freeze_spec_cli_refuses_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = tmp_path / "gate_suite_manifest.json"
    manifest.write_text(json.dumps(_suite_manifest()), encoding="utf-8")
    out = tmp_path / "gate_spec.json"
    argv = ["freeze-spec", "--method", "dflash2", "--suite-manifest", str(manifest), "--out", str(out)]

    assert bench_spec.main(argv) == 0
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert json.loads(out.read_text())["suite"]["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert bench_spec.main(argv) == 2
    # The AL floor arguments are gone: AL is reported, never gated.
    for flag in ("--al-official", "--al-fixed"):
        with pytest.raises(SystemExit):
            bench_spec.main([*argv[:-2], "--out", str(tmp_path / "other.json"), flag, "4.2"])


# ── end-to-end against a fake vLLM server ───────────────────────────────────


class FakeVllm:
    """Minimal vLLM OpenAI server: chat completions (stream / non-stream) + /metrics."""

    def __init__(self, model: str, *, spec: bool, k: int = 7, per_request: bool = True, clip_drafts: bool = False):
        self.model, self.spec, self.k, self.per_request, self.clip = model, spec, k, per_request, clip_drafts
        self.lock = threading.Lock()
        self.counters = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "preemptions": 0, "gen": 0, "prompt": 0}
        self.per_pos = [0] * k
        self.running = 0
        self.payloads: list[dict[str, Any]] = []
        self.wrong_every = 0

    def plan(self, prompt: str) -> tuple[list[int], str]:
        rng = random.Random(hashlib.sha256(prompt.encode()).hexdigest())
        accepted = [rng.randint(0, self.k) for _ in range(rng.randint(3, 8))]
        marker = prompt.rsplit("ANSWER=", 1)
        answer = marker[1].split()[0] if len(marker) == 2 else "42"
        return accepted, f"Reasoning words here. The result is \\boxed{{{answer}}}."

    def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert payload["chat_template_kwargs"] == {"enable_thinking": False}
        for key in ("temperature", "top_p", "top_k", "min_p"):
            assert key in payload
        assert "logit_bias" not in payload and "ignore_eos" not in payload
        prompt = payload["messages"][-1]["content"]
        accepted, text = self.plan(prompt)
        if self.wrong_every and "ANSWER=" in prompt and int(prompt.split("Q")[1].split()[0]) % self.wrong_every == 0:
            text = "The result is \\boxed{-1}."
        steps = len(accepted) if self.spec else 0
        tokens = 1 + sum(a + 1 for a in accepted)
        with self.lock:
            self.payloads.append(payload)
            if self.spec:
                self.counters["drafts"] += steps
                self.counters["draft_tokens"] += self.k * steps - (1 if self.clip else 0)
                self.counters["accepted"] += sum(accepted)
                for value in accepted:
                    for position in range(value):
                        self.per_pos[position] += 1
            self.counters["gen"] += tokens
            self.counters["prompt"] += 10
        spec_metrics = None
        if self.spec and self.per_request:
            hist = [0] * (self.k + 1)
            for value in accepted:
                hist[value] += 1
            spec_metrics = {
                "mean_acceptance_length": 1 + sum(accepted) / steps,
                "draft_acceptance_rate": sum(accepted) / (self.k * steps),
                "acceptance_histogram": hist,
                "num_spec_steps": steps,
                "num_accepted_draft_tokens": sum(accepted),
                "num_draft_tokens": self.k * steps,
                "num_spec_tokens": self.k,
                "per_step_accepted": accepted,
                "per_step_drafted": [self.k] * steps,
            }
        ids = [100 + (i % 50) for i in range(tokens - 1)] + [151645]
        return {"text": text, "tokens": tokens, "ids": ids, "spec": spec_metrics}

    def metrics(self) -> str:
        labels = f'engine="0",model_name="{self.model}"'
        lines = [
            f"vllm:num_requests_running{{{labels}}} {float(self.running)}",
            f"vllm:num_requests_waiting{{{labels}}} 0.0",
            f"vllm:num_preemptions_total{{{labels}}} {float(self.counters['preemptions'])}",
            f"vllm:generation_tokens_total{{{labels}}} {float(self.counters['gen'])}",
            f"vllm:prompt_tokens_total{{{labels}}} {float(self.counters['prompt'])}",
        ]
        if self.spec:
            lines += [
                f"vllm:spec_decode_num_drafts_total{{{labels}}} {float(self.counters['drafts'])}",
                f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} {float(self.counters['draft_tokens'])}",
                f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {float(self.counters['accepted'])}",
            ]
            lines += [
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{i}"}} {float(v)}'
                for i, v in enumerate(self.per_pos)
            ]
        return "\n".join(lines) + "\n"


@pytest.fixture
def fake_vllm() -> Iterator[Any]:
    servers: list[ThreadingHTTPServer] = []

    def start(fake: FakeVllm) -> str:
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                body = fake.metrics().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.running += 1
                try:
                    if payload.get("min_p", 0) > 0 and fake.spec:
                        self.send_response(400)
                        self.end_headers()
                        return
                    out = fake.complete(payload)
                    if payload.get("stream"):
                        self._stream(payload, out)
                    else:
                        self._json(payload, out)
                finally:
                    with fake.lock:
                        fake.running -= 1

            def _json(self, payload: dict[str, Any], out: dict[str, Any]) -> None:
                choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "content": out["text"]},
                    "finish_reason": "stop",
                }
                if payload.get("logprobs"):
                    choice["token_ids"] = out["ids"]
                    choice["logprobs"] = {
                        "content": [
                            {
                                "token": f"token_id:{tok}",
                                "logprob": -0.05,
                                "top_logprobs": [
                                    {"token": f"token_id:{tok + j}", "logprob": -0.05 - j} for j in range(5)
                                ],
                            }
                            for tok in out["ids"]
                        ]
                    }
                body = {
                    "choices": [choice],
                    "usage": {"prompt_tokens": 10, "completion_tokens": out["tokens"]},
                    "metrics": {"speculative_decoding": out["spec"]} if out["spec"] else None,
                }
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self, payload: dict[str, Any], out: dict[str, Any]) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}]
                words = out["text"].split(" ")
                events += [{"choices": [{"index": 0, "delta": {"content": w + " "}}]} for w in words]
                events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": out["tokens"]}}
                if out["spec"]:
                    usage["metrics"] = {"speculative_decoding": out["spec"]}
                events.append(usage)
                for event in events:
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _suite_file(path: Path, tasks: Mapping[str, int]) -> Path:
    rows = []
    for task, count in tasks.items():
        for index in range(count):
            rows.append(
                {
                    "row_id": f"{task}/{index:05d}",
                    "task": task,
                    "macro": task != "humaneval",
                    "separate": task == "humaneval",
                    "messages": [{"role": "user", "content": f"{task} prompt {index}"}],
                }
            )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_quality_pass_end_to_end(tmp_path: Path, fake_vllm: Any) -> None:
    fake = FakeVllm("qsd-run-spec", spec=True)
    url = fake_vllm(fake)
    suite = _suite_file(tmp_path / "suite.jsonl", {"gsm8k": 6, "mt-bench": 5, "humaneval": 4})
    out = tmp_path / "quality.json"
    responses = tmp_path / "responses.jsonl"

    rc = bench_spec.main(
        [
            "quality",
            "--base-url",
            url,
            "--model",
            "qsd-run-spec",
            "--prompts",
            str(suite),
            "--concurrency",
            "3",
            "--warmup",
            "2",
            "--settle",
            "0.01",
            "--bootstrap-resamples",
            "50",
            "--responses-out",
            str(responses),
            "--out",
            str(out),
        ]
    )

    report = json.loads(out.read_text())
    assert rc == 0, report["violations"]
    assert report["valid"] and report["errors"] == 0
    assert report["task_order"] == ["gsm8k", "mt-bench", "humaneval"]
    expected = {}
    for task in report["tasks"]:
        accepted = [
            a
            for i in range({"gsm8k": 6, "mt-bench": 5, "humaneval": 4}[task])
            for a in fake.plan(f"{task} prompt {i}")[0]
        ]
        expected[task] = 1 + sum(accepted) / len(accepted)
        assert report["tasks"][task]["pooled_al"] == pytest.approx(expected[task])
        assert report["tasks"][task]["window"]["valid"]
    assert report["macro"]["tasks"] == ["gsm8k", "mt-bench"]
    assert report["macro"]["al"] == pytest.approx((expected["gsm8k"] + expected["mt-bench"]) / 2)
    assert report["separate"] == {"humaneval": pytest.approx(expected["humaneval"])}
    assert report["macro"]["bootstrap"]["macro_ci"] is not None
    assert len(bench_spec.read_jsonl(responses)) == 15
    assert all(p["temperature"] == 0.0 and p["max_tokens"] in (2048, 128) for p in fake.payloads)

    fake.clip = True  # Δdraft_tokens != 7·Δdrafts from now on
    rc = bench_spec.main(
        [
            "quality",
            "--base-url",
            url,
            "--model",
            "qsd-run-spec",
            "--prompts",
            str(suite),
            "--warmup",
            "0",
            "--settle",
            "0.01",
            "--bootstrap-resamples",
            "10",
            "--out",
            str(out),
        ]
    )
    assert rc == 1
    assert any("Δdraft_tokens" in v for v in json.loads(out.read_text())["violations"])


def test_multi_turn_quality_pass_runs_each_conversation_in_order(tmp_path: Path, fake_vllm: Any) -> None:
    fake = FakeVllm("qsd-run-spec", spec=True)
    url = fake_vllm(fake)
    rows = [
        {
            "row_id": f"mt_bench/{81 + i:05d}",
            "task": "mt_bench",
            "messages": [{"role": "user", "content": f"first {i}"}],
            "turns": [f"first {i}", f"second {i}"],
        }
        for i in range(3)
    ] + [
        {
            "row_id": f"qa/{321 + i:05d}",
            "task": "qa",
            "messages": [{"role": "user", "content": f"question {i}"}],
            "turns": [f"question {i}"],
        }
        for i in range(2)
    ]
    suite = tmp_path / "suite.jsonl"
    suite.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out, responses = tmp_path / "quality.json", tmp_path / "responses.jsonl"
    argv = [
        "quality",
        "--base-url",
        url,
        "--model",
        "qsd-run-spec",
        "--prompts",
        str(suite),
        "--warmup",
        "0",
        "--settle",
        "0.01",
        "--bootstrap-resamples",
        "10",
        "--responses-out",
        str(responses),
        "--out",
        str(out),
        "--multi-turn",
    ]

    assert bench_spec.main(argv) == 0, json.loads(out.read_text())["violations"]

    report = json.loads(out.read_text())
    assert report["multi_turn"] is True and report["valid"] and report["prompts"]["rows"] == 5
    # Turn 2 is sent with the user turn 1 and the reply to it before it.
    second = [p for p in fake.payloads if p["messages"][-1]["content"].startswith("second")]
    assert len(second) == 3
    for payload in second:
        index = payload["messages"][-1]["content"].split()[-1]
        assert [m["role"] for m in payload["messages"]] == ["user", "assistant", "user"]
        assert payload["messages"][0]["content"] == f"first {index}"
        assert payload["messages"][1]["content"] == fake.plan(f"first {index}")[1]
    # A conversation is one request record whose counters sum both turns; the window agrees with the requests.
    accepted = [a for i in range(3) for turn in ("first", "second") for a in fake.plan(f"{turn} {i}")[0]]
    assert report["tasks"]["mt_bench"]["pooled_al"] == pytest.approx(1 + sum(accepted) / len(accepted))
    assert report["tasks"]["mt_bench"]["requests"]["totals"]["num_spec_steps"] == len(accepted)
    records = {record["row_id"]: record for record in bench_spec.read_jsonl(responses)}
    assert len(records) == 5 and len(records["mt_bench/00081"]["turns"]) == 2
    first = records["mt_bench/00081"]
    assert first["spec"]["num_spec_steps"] == sum(turn["spec"]["num_spec_steps"] for turn in first["turns"])
    assert first["completion_tokens"] == sum(turn["completion_tokens"] for turn in first["turns"])
    assert "turns" not in records["qa/00321"]

    # Without --multi-turn only the first turn of each row is sent.
    fake.payloads.clear()
    assert bench_spec.main(argv[:-1]) == 0
    assert all(len(p["messages"]) == 1 for p in fake.payloads)
    assert json.loads(out.read_text())["multi_turn"] is False


def test_sum_spec_metrics_merges_turns() -> None:
    turn = {
        "num_spec_steps": 2,
        "num_draft_tokens": 14,
        "num_accepted_draft_tokens": 5,
        "acceptance_histogram": [0, 0, 1, 1, 0, 0, 0, 0],
        "per_step_accepted": [2, 3],
        "per_step_drafted": [7, 7],
        "num_spec_tokens": 7,
    }
    merged = bench_spec.sum_spec_metrics([turn, {**turn, "num_accepted_draft_tokens": 7, "per_step_accepted": [3, 4]}])
    assert merged is not None
    assert (
        merged["num_spec_steps"] == 4 and merged["num_accepted_draft_tokens"] == 12 and merged["num_draft_tokens"] == 28
    )
    assert merged["acceptance_histogram"] == [0, 0, 2, 2, 0, 0, 0, 0]
    assert merged["per_step_accepted"] == [2, 3, 3, 4] and merged["per_step_drafted"] == [7, 7, 7, 7]
    assert merged["mean_acceptance_length"] == pytest.approx(4.0) and merged["num_spec_tokens"] == 7
    assert bench_spec.sum_spec_metrics([turn, None]) is None


def test_speed_windows_and_correctness_traces_end_to_end(tmp_path: Path, fake_vllm: Any) -> None:
    spec_fake = FakeVllm("qsd-run-spec", spec=True, per_request=False)
    base_fake = FakeVllm("qsd-run-base", spec=False)
    spec_url, base_url = fake_vllm(spec_fake), fake_vllm(base_fake)
    prompts = _suite_file(tmp_path / "speed.jsonl", {"gsm8k": 6, "alpaca": 6})
    windows = {}
    for arm, url, model in (("baseline", base_url, "qsd-run-base"), ("spec", spec_url, "qsd-run-spec")):
        out = tmp_path / f"{arm}.json"
        rc = bench_spec.main(
            [
                "speed-window",
                "--base-url",
                url,
                "--model",
                model,
                "--prompts",
                str(prompts),
                "--arm",
                arm,
                "--round",
                "1",
                "--concurrency",
                "2",
                "--warmup",
                "4",
                "--settle",
                "0.01",
                "--out",
                str(out),
            ]
        )
        windows[arm] = json.loads(out.read_text())
        assert rc == 0, windows[arm]["window"]["violations"]
    assert windows["baseline"]["al"] is None and windows["spec"]["al"] > 1
    assert all(row["ttft"] is not None and row["e2e"] >= row["ttft"] for row in windows["spec"]["requests"])
    assert all(p.get("stream_options") == {"include_usage": True} for p in spec_fake.payloads)
    assert windows["spec"]["completion_tokens"] == sum(r["completion_tokens"] for r in windows["spec"]["requests"])

    # A spec server that still attaches per-request metrics invalidates a timing window.
    spec_fake.per_request = True
    out = tmp_path / "spec_metrics_on.json"
    assert (
        bench_spec.main(
            [
                "speed-window",
                "--base-url",
                spec_url,
                "--model",
                "qsd-run-spec",
                "--prompts",
                str(prompts),
                "--arm",
                "spec",
                "--round",
                "2",
                "--concurrency",
                "2",
                "--warmup",
                "4",
                "--settle",
                "0.01",
                "--out",
                str(out),
            ]
        )
        == 1
    )
    assert any("per-request" in v for v in json.loads(out.read_text())["window"]["violations"])
    with pytest.raises(SystemExit):
        bench_spec.main(["speed-window", "--base-url", spec_url])
    assert (
        bench_spec.main(
            [
                "speed-window",
                "--base-url",
                spec_url,
                "--model",
                "qsd-run-spec",
                "--prompts",
                str(prompts),
                "--arm",
                "spec",
                "--round",
                "3",
                "--concurrency",
                "4",
                "--warmup",
                "4",
            ]
        )
        == 2
    )  # warmup < 2C

    traces = {}
    for arm, url, model in (("baseline", base_url, "qsd-run-base"), ("spec", spec_url, "qsd-run-spec")):
        traces[arm] = tmp_path / f"trace_{arm}.json"
        assert (
            bench_spec.main(
                [
                    "correctness-trace",
                    "--base-url",
                    url,
                    "--model",
                    model,
                    "--prompts",
                    str(prompts),
                    "--arm",
                    arm,
                    "--out",
                    str(traces[arm]),
                ]
            )
            == 0
        )
    report_path = tmp_path / "correctness.json"
    assert (
        bench_spec.main(
            [
                "correctness-check",
                "--reference",
                str(traces["baseline"]),
                "--baseline-repeat",
                str(traces["baseline"]),
                "--spec",
                str(traces["spec"]),
                "--out",
                str(report_path),
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text())
    assert report["status"] == "pass" and report["spec"]["trace_spec.json"]["diverged"] == 0
    meta, rows = bench_spec.load_trace(traces["spec"])
    assert meta["arm"] == "spec" and all(row["token_ids_match"] for row in rows.values())
    assert all(row["ids"][-1] == 151645 and len(row["top"][0]) == 5 for row in rows.values())


def test_gsm8k_run_and_compare_end_to_end(tmp_path: Path, fake_vllm: Any) -> None:
    data = tmp_path / "gsm8k_test.jsonl"
    rows = [{"question": f"Q{i} what is it? ANSWER={i * 3}", "answer": f"work\n#### {i * 3}"} for i in range(60)]
    data.write_text(gsm8k_eval.canonical_jsonl(rows), encoding="utf-8")
    base = FakeVllm("qsd-run-base", spec=False)
    spec = FakeVllm("qsd-run-spec", spec=True, per_request=False)
    spec.wrong_every = 7
    outputs = {}
    for arm, fake in (("baseline", base), ("spec", spec)):
        url = fake_vllm(fake)
        outputs[arm] = tmp_path / f"gsm8k_{arm}.json"
        assert (
            gsm8k_eval.main(
                [
                    "run",
                    "--base-url",
                    url,
                    "--model",
                    fake.model,
                    "--arm",
                    arm,
                    "--data",
                    str(data),
                    "--allow-unpinned-data",
                    "--concurrency",
                    "4",
                    "--out",
                    str(outputs[arm]),
                ]
            )
            == 0
        )
    assert all(p["messages"][0]["content"].endswith("within \\boxed{}.") for p in base.payloads)
    compare = tmp_path / "compare.json"
    rc = gsm8k_eval.main(
        ["compare", "--baseline", str(outputs["baseline"]), "--spec", str(outputs["spec"]), "--out", str(compare)]
    )
    result = json.loads(compare.read_text())
    assert result["accuracy"]["baseline"] == 1.0
    assert result["mcnemar"]["worse_only"] == 9 and result["mcnemar"]["better_only"] == 0
    # Only 60 items here: the full-size rule is checked, so the comparison is invalid.
    assert result["verdict"] == "invalid" and rc == 1
    assert any("1319" in problem for problem in result["problems"])
    document = json.loads(outputs["spec"].read_text())
    assert document["schema"] == gsm8k_eval.SCHEMA_RUN and document["items"] == 60 and len(document["records"]) == 60
    # Plain JSONL records are accepted too.
    jsonl = tmp_path / "spec_records.jsonl"
    jsonl.write_text("".join(json.dumps(record) + "\n" for record in document["records"]), encoding="utf-8")
    assert gsm8k_eval._load_records(jsonl) == gsm8k_eval._load_records(outputs["spec"])


# --------------------------------------------------------------------------- adversarial-review regressions


def test_aggregate_c_gate_keeps_failed_requests_and_separates_invalid_from_fail() -> None:
    spec = bench_spec.build_gate_spec(method="dflash2", suite_manifest=_suite_manifest(), suite_manifest_sha256="m")
    assert spec["speed"]["inconclusive_extension"] == {
        "rounds_per_extension": 2,
        "max_total_rounds_factor": 2,
        "rule": "within k·sigma below a floor: add ABBA rounds and compare all windows again, up to the cap",
    }
    quality = _quality({"gsm8k": 5.0, "math500": 4.0})
    correctness = {"status": "pass", "failures": [], "warnings": []}
    gsm8k_ok = {"verdict": "pass", "accuracy": {}, "mcnemar": {}, "format": {}}
    clean = bench_spec.aggregate(
        spec, "x", quality=quality, correctness=correctness, gsm8k=gsm8k_ok, speed_errors={"windows": []}
    )
    assert clean["c"]["status"] == "pass" and clean["c"]["items"]["speed_request_errors"]["status"] == "pass"
    # A speculative timing window that lost a request is a C failure, even though the window was retried.
    erred = bench_spec.aggregate(
        spec,
        "x",
        quality=quality,
        correctness=correctness,
        gsm8k=gsm8k_ok,
        speed_errors={"windows": [{"label": "speed-abba-c32-r1-spec", "errors": 1}]},
    )
    assert erred["c"]["status"] == "fail" and erred["c"]["items"]["speed_request_errors"]["errors"] == 1
    # A GSM8K comparison that cannot judge (e.g. a 256-item plumbing run) is invalid -- never a spec failure.
    limited = {"verdict": "invalid", "accuracy": {}, "mcnemar": {}, "format": {}, "problems": ["256 paired items"]}
    invalid = bench_spec.aggregate(spec, "x", quality=quality, correctness=correctness, gsm8k=limited)
    assert invalid["c"]["status"] == "invalid" and invalid["overall"]["c"] == "invalid"
    failing = bench_spec.aggregate(
        spec, "x", quality=quality, correctness={**correctness, "status": "fail"}, gsm8k=limited
    )
    assert failing["c"]["status"] == "fail"  # a real failure is never hidden behind an invalid item


def test_report_only_accepts_the_t1_gsm8k_comparison() -> None:
    compare = gsm8k_eval.compare_arms(
        _gsm8k_records(["correct", "wrong"] * 2)
        | {
            (i, 1): {"index": i, "sample": 1, "class": "correct", "correct": True, "lenient_correct": True}
            for i in range(4)
        },
        _gsm8k_records(["correct"] * 4)
        | {
            (i, 1): {"index": i, "sample": 1, "class": "correct", "correct": True, "lenient_correct": True}
            for i in range(4)
        },
    )
    summary = bench_spec.summarize_report_only(compare)
    assert summary["kind"] == "gsm8k" and summary["verdict"] == "report_only"
    assert summary["samples_per_question"] == 2 and summary["mean_accuracy"]["spec"] == 1.0


def _load_from(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # dataclasses resolve their module through sys.modules
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def test_suite_and_gsm8k_guards_accept_runner_container_layout(tmp_path: Path) -> None:
    """Inside a runner container only ``common/`` is mounted at ``/runner``.

    The packaged-tree guard must not index past the filesystem root there (it
    raised IndexError at ``parents[3]`` on the first real gate fetch); it still
    refuses writes into the assets tree of a checkout.
    """
    runner = tmp_path / "runner" / "scripts"
    runner.mkdir(parents=True)
    for name in ("gate_suite", "gsm8k_eval"):
        (runner / f"{name}.py").write_bytes((_SCRIPTS / f"{name}.py").read_bytes())
    shallow = _load_from(runner / "gate_suite.py", "qsd_test_shallow_gate_suite")
    assert shallow._packaged_assets_root() is None
    shallow._refuse_source_tree(tmp_path / "gate")  # no IndexError, no refusal

    with pytest.raises(gate_suite.GateSuiteError, match="packaged assets tree"):
        gate_suite._refuse_source_tree(_SCRIPTS.parents[2] / "gate_out")
    with pytest.raises(gsm8k_eval.Gsm8kError, match="packaged assets tree"):
        gsm8k_eval.fetch(_SCRIPTS.parents[2] / "gsm8k_out", parquet=tmp_path / "missing.parquet")
