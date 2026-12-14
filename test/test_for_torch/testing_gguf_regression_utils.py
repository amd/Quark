#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Helpers for the GGUF architecture validation set: small checkpoints that have the tensor names and shapes of a real
model (read from its safetensors headers, no weights downloaded), whose weights are generated deterministically, and
the summary of a GGUF file that is compared with the one of ``convert_hf_to_gguf.py`` of llama.cpp.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version

# gguf, transformers, huggingface_hub and safetensors are optional: the tests that use these helpers are skipped (not
# failed at collection) without them. The GGUF writers need `gguf` when their classes are defined, so the check comes
# before they are imported.
if not is_gguf_available_and_minimum_version():
    pytest.skip("gguf is not installed", allow_module_level=True)

import gguf  # noqa: E402

from quark.torch.export.gguf_export.api import convert_exported_model_to_gguf  # noqa: E402
from quark.torch.export.gguf_export.config_driven_model_writer import (  # noqa: E402
    ARCHITECTURE_CONFIGS,
    ConfigDrivenModelWriter,
    register_architecture_configs,
)
from quark.torch.export.gguf_export.gguf_model_writer import ModelWriter  # noqa: E402

hf_hub_download = pytest.importorskip("huggingface_hub").hf_hub_download
save_file = pytest.importorskip("safetensors.torch").save_file
AutoConfig = pytest.importorskip("transformers").AutoConfig

LAYER_COUNT_KEYS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers", "num_blocks")
EXPERT_COUNT_KEYS = (
    "num_experts",
    "num_local_experts",
    "n_routed_experts",
    "moe_num_experts",
    "num_routed_experts",
    "n_experts",
)
EXPERTS_PER_TOKEN_KEYS = ("num_experts_per_tok", "moe_topk", "top_k", "moe_k")
NEXT_TOKEN_LAYER_KEYS = ("num_nextn_predict_layers", "mtp_num_hidden_layers")
LAYER_NAME_PATTERN = re.compile(r"(?:^|\.)(layers|h|blocks|layer|block|decoder_layers)\.(\d+)\.")
EXPERT_NAME_PATTERN = re.compile(r"\.experts\.(\d+)\.")
SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2}
WEIGHT_SCALE = 0.04
GENERATION_CHUNK = 2**24
MAXIMUM_LISTED_ARRAY = 64


class ShrinkInfo:
    """What the shrinking of a configuration removed: the number of layers, experts and next-token layers it had."""

    def __init__(self) -> None:
        self.layers: int | None = None
        self.experts: int | None = None
        self.next_token_layers = 0
        self.dequantized_fp8 = False


def shrink_config(node: Any, layers: int, experts: int, info: ShrinkInfo) -> None:
    """
    Reduce, in place, the number of decoder layers to ``layers`` and of experts to ``experts`` in a configuration and
    in every configuration nested in it, with the per-layer lists that go with the layer count.

    :param Any node: The configuration dictionary (or a value inside it).
    :param int layers: The number of layers to keep.
    :param int experts: The largest number of experts to keep.
    :param ShrinkInfo info: Receives the original counts.
    """
    if not isinstance(node, dict):
        return
    for key in LAYER_COUNT_KEYS:
        if isinstance(node.get(key), int) and node[key] > layers:
            info.layers = info.layers or node[key]
            original_count = node[key]
            node[key] = layers
            for other_key, value in list(node.items()):
                is_per_layer_list = isinstance(value, list) and len(value) == original_count
                if is_per_layer_list and other_key != "architectures" and not isinstance(value[0], dict | list):
                    node[other_key] = value[:layers]
    for key in EXPERT_COUNT_KEYS:
        if isinstance(node.get(key), int) and node[key] > experts:
            info.experts = info.experts or node[key]
            node[key] = experts
    for key in EXPERTS_PER_TOKEN_KEYS:
        if isinstance(node.get(key), int):
            node[key] = min(node[key], max(1, experts // 2))
    for key in NEXT_TOKEN_LAYER_KEYS:
        if isinstance(node.get(key), int):
            info.next_token_layers = max(info.next_token_layers, node[key])
    for value in node.values():
        shrink_config(value, layers, experts, info)


def plan_tensors(
    tensors: dict[str, tuple[str, list[int]]], layers: int, experts: int, info: ShrinkInfo
) -> dict[str, tuple[str, list[int]]]:
    """
    Choose the tensors of the small checkpoint: those of the first ``layers`` layers (the next-token prediction layers
    are renumbered to follow them), the first ``experts`` experts, and the tensors outside the layers.

    :param dict tensors: The ``(dtype, shape)`` of every tensor of the real model, by name.
    :param int layers: The number of layers kept.
    :param int experts: The largest number of experts kept.
    :param ShrinkInfo info: The counts that :py:func:`shrink_config` found.
    :return: The ``(dtype, shape)`` of the kept tensors, by name.
    :rtype: dict
    """
    if info.layers is None:
        layer_indices = [int(match.group(2)) for match in map(LAYER_NAME_PATTERN.search, tensors) if match]
        info.layers = max(layer_indices, default=-1) + 1
    planned: dict[str, tuple[str, list[int]]] = {}
    for name, (dtype, shape) in tensors.items():
        layer_match = LAYER_NAME_PATTERN.search(name)
        if layer_match:
            layer_index = int(layer_match.group(2))
            is_next_token_layer = info.layers <= layer_index < info.layers + info.next_token_layers
            if is_next_token_layer:
                renumbered = str(layers + layer_index - info.layers)
                name = name[: layer_match.start(2)] + renumbered + name[layer_match.end(2) :]
            elif layer_index >= layers:
                continue
        expert_match = EXPERT_NAME_PATTERN.search(name)
        if expert_match and int(expert_match.group(1)) >= experts:
            continue
        kept_shape = list(shape)
        is_fused_experts = info.experts and not expert_match and "experts" in name and kept_shape
        if is_fused_experts and kept_shape[0] == info.experts:
            kept_shape[0] = experts
        planned[name] = (dtype, kept_shape)
    return _as_dequantized_checkpoint(planned, info)


_FP8_SCALE_SUFFIXES = ("_scale_inv", ".weight_scale", ".input_scale", ".activation_scale", ".k_scale", ".v_scale")


def _as_dequantized_checkpoint(
    planned: dict[str, tuple[str, list[int]]], info: ShrinkInfo
) -> dict[str, tuple[str, list[int]]]:
    """
    Quark quantizes a model of floating point weights, so a checkpoint that was stored in FP8 is planned as the
    ``BF16`` weights it dequantizes to (without its scales), and one stored in ``F16`` as ``BF16`` (the converter
    writes ``float32`` for every type, while the writer keeps ``float16`` weights as they are).
    """
    info.dequantized_fp8 = any(dtype.startswith("F8") for dtype, _ in planned.values())
    result = {}
    for name, (dtype, shape) in planned.items():
        if info.dequantized_fp8 and name.endswith(_FP8_SCALE_SUFFIXES):
            continue
        result[name] = ("BF16" if dtype in ("F16",) or dtype.startswith("F8") else dtype, shape)
    return result


def planned_bytes(planned: dict[str, tuple[str, list[int]]]) -> int:
    """The size of the checkpoint that :py:func:`write_checkpoint` writes."""
    return sum(int(np.prod(shape)) * DTYPE_BYTES.get(dtype, 1) for dtype, shape in planned.values())


def deterministic_tensor(name: str, dtype: str, shape: list[int]) -> torch.Tensor:
    """
    The weights of one tensor, generated from its name with integer arithmetic only, so that they are the same on every
    machine and for every version of torch and numpy. Floating point: ``value = ((i * 6364136223846793005 + seed) >> 40)
    / 2**24 - 0.5``, with ``i`` the index of the element, ``seed`` the first 8 bytes of ``sha256(name)`` and ``value``
    scaled by ``0.04`` and cast to the dtype; other types: zeros. The same filler is in ``tools/materialize.py`` of the
    reference repository.

    :param str name: The name of the tensor.
    :param str dtype: The safetensors dtype, e.g. ``"BF16"``.
    :param list[int] shape: The shape.
    :return: The tensor.
    :rtype: torch.Tensor
    """
    torch_dtype = SAFETENSORS_DTYPES[dtype]
    if not torch_dtype.is_floating_point:
        return torch.zeros(shape, dtype=torch_dtype)
    count = int(np.prod(shape))
    seed = np.uint64(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little"))
    multiplier = np.uint64(6364136223846793005)
    flat = np.empty(count, dtype=np.float32)
    for start in range(0, count, GENERATION_CHUNK):
        stop = min(start + GENERATION_CHUNK, count)
        mixed = np.arange(start, stop, dtype=np.uint64) * multiplier + seed
        uniform = (mixed >> np.uint64(40)).astype(np.float32) / np.float32(2**24) - np.float32(0.5)
        flat[start:stop] = uniform * np.float32(WEIGHT_SCALE)
    return torch.from_numpy(flat).reshape(shape).to(torch_dtype)


def write_checkpoint(planned: dict[str, tuple[str, list[int]]], path: Path) -> None:
    """
    Write the small checkpoint as one safetensors file.

    :param dict planned: The ``(dtype, shape)`` of every tensor, by name.
    :param Path path: The file to write.
    """
    tensors = {name: deterministic_tensor(name, dtype, shape) for name, (dtype, shape) in planned.items()}
    save_file(tensors, str(path))


def _array_summary(value: list[Any]) -> Any:
    if len(value) <= MAXIMUM_LISTED_ARRAY and all(isinstance(item, int | float | bool) for item in value):
        return [item.item() if hasattr(item, "item") else item for item in value]
    digest = hashlib.sha256(json.dumps([str(item) for item in value]).encode()).hexdigest()
    return {"length": len(value), "sha256": digest}


def _scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def summarize_gguf(path: Path) -> dict[str, Any]:
    """
    The summary of a GGUF file that is compared between Quark and llama.cpp: the metadata except ``general.*`` (the
    ``tokenizer.*`` arrays by their hash), and the type, shape and hash of the bytes of every tensor.

    :param Path path: The GGUF file.
    :return: ``{"metadata": ..., "tensors": ...}``, which is JSON serializable.
    :rtype: dict
    """
    reader = gguf.GGUFReader(str(path))
    metadata: dict[str, Any] = {}
    for key, field in reader.fields.items():
        if key.startswith(("GGUF.", "general.")):
            continue
        contents = field.contents()
        metadata[key] = _array_summary(list(contents)) if isinstance(contents, list | np.ndarray) else _scalar(contents)
    tensors: dict[str, Any] = {}
    for tensor in reader.tensors:
        digest = hashlib.sha256(np.ascontiguousarray(tensor.data).tobytes()).hexdigest()
        tensors[tensor.name] = {
            "type": tensor.tensor_type.name,
            "shape": [int(dim) for dim in tensor.shape],
            "sha256": digest,
        }
    return {"metadata": metadata, "tensors": tensors}


def differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """
    List how two summaries of :py:func:`summarize_gguf` differ, one line per metadata key and tensor.

    :param dict expected: The summary of the oracle.
    :param dict actual: The summary of the file that Quark wrote.
    :return: The differences, empty when the summaries are equal.
    :rtype: list[str]
    """
    lines = []
    for section in ("metadata", "tensors"):
        for key in sorted(set(expected[section]) | set(actual[section])):
            if key not in actual[section]:
                lines.append(f"{section}: {key} is missing")
            elif key not in expected[section]:
                lines.append(f"{section}: {key} is not expected")
            elif expected[section][key] != actual[section][key]:
                lines.append(f"{section}: {key}: expected {expected[section][key]!r}, got {actual[section][key]!r}")
    return lines


def llama_cpp_commit(llama_cpp_directory: Path) -> str:
    """The commit of a llama.cpp checkout, read from ``.git`` without running git."""
    head = (llama_cpp_directory / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        return (llama_cpp_directory / ".git" / head[5:]).read_text().strip()
    return head


TOKENIZER_FILE_PATTERN = re.compile(
    r"^(tokenizer.*|.*\.model|.*\.tiktoken|vocab.*|merges\.txt|special_tokens_map\.json|added_tokens\.json|"
    r"generation_config\.json|.*\.jinja|chat_template.*|preprocessor_config\.json)$"
)
STORED_TOKENIZER_FILE_LIMIT = 1_000_000


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_shell(
    shell_directory: Path,
    *,
    source_repo: str,
    revision: str,
    layers: int,
    experts: int,
    shrunk_config: dict[str, Any],
    writer_config: dict[str, Any],
    planned: dict[str, tuple[str, list[int]]],
    golden: dict[str, Any],
    architecture_config: dict[str, Any],
    llama_cpp_directory: Path,
    snapshot_directory: Path,
    status: str,
    cause: str = "",
) -> None:
    """
    Write the shell of a shrunk model: everything that is needed to rebuild its checkpoint and the answer of the
    oracle, without the weights. Tokenizer files of less than 1 MB are stored, the others are listed with their hash so
    that they can be downloaded from the Hugging Face hub.

    :param Path shell_directory: The directory to write (created).
    :param str source_repo: The Hugging Face repository of the real model.
    :param str revision: Its revision (commit hash).
    :param int layers: The number of layers kept.
    :param int experts: The largest number of experts kept.
    :param dict shrunk_config: The ``config.json`` of the shrunk model.
    :param dict writer_config: The configuration that the writer stage of Quark receives (``config`` of the JSON export).
    :param dict planned: The ``(dtype, shape)`` of every tensor of the checkpoint, by name.
    :param dict golden: The summary of the oracle file, from :py:func:`summarize_gguf`.
    :param dict architecture_config: The architecture config that was verified.
    :param Path llama_cpp_directory: The llama.cpp checkout that is the oracle.
    :param Path snapshot_directory: The downloaded files of the real model, for the tokenizer.
    :param str status: ``"pass"`` or ``"differences"``.
    :param str cause: What differs, for ``"differences"``.
    """
    shell_directory.mkdir(parents=True, exist_ok=True)
    tokenizer_directory = shell_directory / "tokenizer"
    tokenizer_files = []
    for file in sorted(snapshot_directory.iterdir()):
        if not file.is_file() or file.name == "config.json" or not TOKENIZER_FILE_PATTERN.match(file.name):
            continue
        entry = {"name": file.name, "size": file.stat().st_size, "sha256": _file_sha256(file)}
        entry["stored"] = entry["size"] < STORED_TOKENIZER_FILE_LIMIT
        if entry["stored"]:
            tokenizer_directory.mkdir(exist_ok=True)
            (tokenizer_directory / file.name).write_bytes(file.read_bytes())
        tokenizer_files.append(entry)
    manifest = {
        "source_repo": source_repo,
        "revision": revision,
        "layers": layers,
        "experts": experts,
        "llama_cpp_commit": llama_cpp_commit(llama_cpp_directory),
        "status": status,
        "cause": cause,
        "tensors": len(planned),
        "tokenizer_files": tokenizer_files,
    }
    files = {
        "config.json": shrunk_config,
        "writer_config.json": writer_config,
        "tensors.json": {name: [dtype, shape] for name, (dtype, shape) in planned.items()},
        "golden.json": golden,
        "architecture_config.json": architecture_config,
        "manifest.json": manifest,
    }
    for file_name, content in files.items():
        (shell_directory / file_name).write_text(json.dumps(content, indent=1, sort_keys=file_name == "tensors.json"))


def materialize_shell(shell_directory: Path, destination: Path, download_tokenizer: bool) -> bool:
    """
    Rebuild the small checkpoint of a shell in ``destination``: ``config.json``, the tokenizer files and
    ``model.safetensors`` with the deterministic weights.

    :param Path shell_directory: The shell.
    :param Path destination: The directory to write (created).
    :param bool download_tokenizer: Whether the tokenizer files that the shell does not store are downloaded from the
        Hugging Face hub.
    :return: Whether every tokenizer file is there.
    :rtype: bool
    """
    destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((shell_directory / "manifest.json").read_text())
    (destination / "config.json").write_text((shell_directory / "config.json").read_text())
    complete = True
    for entry in manifest["tokenizer_files"]:
        if entry["stored"]:
            (destination / entry["name"]).write_bytes((shell_directory / "tokenizer" / entry["name"]).read_bytes())
            continue
        if not download_tokenizer:
            complete = False
            continue
        try:
            downloaded = hf_hub_download(manifest["source_repo"], entry["name"], revision=manifest["revision"])
        except Exception:  # offline, or the file is gone
            complete = False
            continue
        if _file_sha256(Path(downloaded)) != entry["sha256"]:
            raise ValueError(f"The tokenizer file {entry['name']} of {manifest['source_repo']} has changed.")
        (destination / entry["name"]).write_bytes(Path(downloaded).read_bytes())
    tensors = json.loads((shell_directory / "tensors.json").read_text())
    write_checkpoint(
        {name: (dtype, shape) for name, (dtype, shape) in tensors.items()}, destination / "model.safetensors"
    )
    return complete


def run_writer_stage(
    model_directory: Path,
    writer_config: dict[str, Any],
    architecture_config: dict[str, Any],
    output: Path,
    with_vocabulary: bool = True,
) -> None:
    """
    Run the writer stage of the GGUF export (the second stage, which reads the JSON and the safetensors file of the
    exported model) on a checkpoint, with an architecture config, as the export of an unquantized model does.

    :param Path model_directory: The checkpoint: ``model.safetensors`` and the tokenizer files.
    :param dict writer_config: The ``config`` entry of the JSON of the export, the Hugging Face configuration.
    :param dict architecture_config: The architecture config to register and use.
    :param Path output: The GGUF file to write.
    :param bool with_vocabulary: Whether the tokenizer files are complete. Without them no vocabulary is written.
    """
    architectures = list(
        dict.fromkeys([*architecture_config["architectures"], *writer_config.get("architectures", [])])
    )
    configs_before = dict(ARCHITECTURE_CONFIGS)
    writers_before = dict(ModelWriter._model_classes)
    with tempfile.TemporaryDirectory() as temporary_directory:
        json_path = Path(temporary_directory) / "model.json"
        json_path.write_text(json.dumps({"config": writer_config, "structure": {}}))
        config_path = Path(temporary_directory) / "architecture.json"
        config_path.write_text(json.dumps({**architecture_config, "architectures": architectures}))
        try:
            for architecture in architectures:
                ARCHITECTURE_CONFIGS.pop(architecture, None)
                ModelWriter._model_classes.pop(architecture, None)
            register_architecture_configs(config_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            vocabulary = (
                nullcontext()
                if with_vocabulary
                else patch.object(ConfigDrivenModelWriter, "set_vocab", lambda self: None)
            )
            with vocabulary:
                convert_exported_model_to_gguf(
                    "model", json_path, model_directory / "model.safetensors", model_directory, output
                )
        finally:
            ARCHITECTURE_CONFIGS.clear()
            ARCHITECTURE_CONFIGS.update(configs_before)
            ModelWriter._model_classes.clear()
            ModelWriter._model_classes.update(writers_before)


def export_config(model_directory: Path) -> dict[str, Any]:
    """
    The Hugging Face configuration that the export of Quark keeps in its JSON for a checkpoint: the entries of the
    ``transformers`` configuration that differ from its defaults (or the file when ``transformers`` does not know the
    model), with the tie of the output layer as the checkpoint says it, which is what ``convert_hf_to_gguf.py`` reads.

    :param Path model_directory: The checkpoint with its ``config.json``.
    :return: The configuration.
    :rtype: dict
    """
    raw_config = json.loads((model_directory / "config.json").read_text())
    try:
        config = AutoConfig.from_pretrained(model_directory).to_diff_dict()
    except Exception:  # transformers does not know the architecture
        config = dict(raw_config)
    text_config = raw_config.get("text_config") if isinstance(raw_config.get("text_config"), dict) else {}
    config["tie_word_embeddings"] = bool(
        raw_config.get("tie_word_embeddings", text_config.get("tie_word_embeddings", False))
    )
    config.setdefault("architectures", raw_config.get("architectures") or [])
    return config
