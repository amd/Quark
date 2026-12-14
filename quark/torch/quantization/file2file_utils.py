#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared helpers for the file-to-file quantization flow.

Model-free utilities that resolve checkpoint structure from tensor names alone,
without materializing an ``nn.Module``. Used by the file-to-file quantization and
rotation paths.
"""

from __future__ import annotations

import contextlib
import fnmatch
import json
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from quark.common.utils.import_utils import is_safetensors_available

if TYPE_CHECKING:
    import torch

if is_safetensors_available():
    from safetensors import safe_open


class ShardTensorReader:
    """Read indexed tensors with one open handle per source shard.

    Handles are scoped to the recovery pass; weights are loaded only on demand.
    """

    def __init__(self, path: str, weight_map: dict[str, str] | None, device: str | torch.device) -> None:
        self.path = Path(path)
        self.weight_map = weight_map or {}
        self.device = str(device)
        self.stack = contextlib.ExitStack()
        self.files: dict[str, Any] = {}

    def __enter__(self) -> ShardTensorReader:
        self.local_file = self.stack.enter_context(safe_open(str(self.path), framework="pt", device=self.device))
        self.local_keys = set(self.local_file.keys())
        self.local_shard = next(
            (self.weight_map[name] for name in self.local_keys if name in self.weight_map), self.path.name
        )
        self.source_root = self.path.parents[len(Path(self.local_shard).parts) - 1]
        self.files[self.local_shard] = self.local_file
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stack.close()

    def _open(self, filename: str) -> Any:
        if filename not in self.files:
            self.files[filename] = self.stack.enter_context(
                safe_open(str(self.source_root / filename), framework="pt", device=self.device)
            )
        return self.files[filename]

    def exists(self, name: str) -> bool:
        """Whether a tensor is local or listed in the checkpoint index."""
        return name in self.local_keys or name in self.weight_map

    def get_tensor(self, name: str) -> torch.Tensor:
        """Load one tensor without materializing its shard's other payloads."""
        filename = self.local_shard if name in self.local_keys else self.weight_map.get(name)
        if filename is None:
            raise ValueError(f"Missing companion tensor '{name}' in '{self.path}' and its source index")
        return self._open(filename).get_tensor(name)  # type: ignore[no-any-return]


__all__ = ["iter_layer_indices", "match_modules"]


@dataclass(frozen=True)
class CheckpointTensor:
    """Physical payload and logical shape, independent of loader policy."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    stored_bytes: int
    logical_shape: tuple[int, ...] | None
    quantization_mode: str | None = None

    def restored_bytes(self, element_size: int) -> int:
        if self.logical_shape is None:
            raise ValueError(f"Unknown packed layout for {self.name}")
        # Packed integer payloads are restored as floats, not int32 words.
        size = (
            element_size
            if self.name.endswith(".weight_packed")
            else max(element_size, {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4}.get(self.dtype, 1))
        )
        return math.prod(self.logical_shape) * size


def read_checkpoint_inventory(model_path: str) -> dict[str, CheckpointTensor]:
    """Read tensor headers and small packed-shape metadata across checkpoint shards.

    :param str model_path: Local safetensors checkpoint directory.
    :return: Physical tensor inventory; unknown packed layouts have no logical shape.
    :rtype: dict[str, CheckpointTensor]
    """
    source = Path(model_path)
    index = source / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    paths = (
        {source / filename for filename in weight_map.values()}
        if weight_map is not None
        else set(source.glob("*.safetensors"))
    )
    inventory = {}
    shapes = {}
    for path in sorted(paths):
        # Header offsets give exact serialized bytes, including sub-byte formats.
        with path.open("rb") as shard:
            header_length = struct.unpack("<Q", shard.read(8))[0]
            header = json.loads(shard.read(header_length))
            for name, entry in header.items():
                if name == "__metadata__" or (
                    weight_map is not None and weight_map.get(name) != path.relative_to(source).as_posix()
                ):
                    continue
                if name in inventory:
                    raise ValueError(f"Duplicate checkpoint tensor without an unambiguous index: {name}")
                shape = tuple(entry["shape"])
                start, end = entry["data_offsets"]
                inventory[name] = CheckpointTensor(name, entry["dtype"], shape, end - start, shape)
                if name.endswith(".weight_shape"):
                    count = math.prod(shape)
                    code = {"I32": "i", "I64": "q"}.get(entry["dtype"])
                    if code is not None and 1 <= count <= 8 and end - start == count * struct.calcsize(code):
                        shard.seek(8 + header_length + start)
                        shapes[name] = struct.unpack("<" + code * count, shard.read(end - start))
    config_path = source / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    from quark.torch.utils.llm.config import get_quantization_config

    recipe = get_quantization_config(config) or {}
    compressed_mxfp4 = (
        recipe.get("quant_method") == "compressed-tensors" and recipe.get("format") == "mxfp4-pack-quantized"
    )
    source_nvfp4 = (
        recipe.get("quant_method") == "compressed-tensors" and recipe.get("format") == "nvfp4-pack-quantized"
    ) or (recipe.get("quant_method") == "mxfp8" and recipe.get("moe_quant_format") == "nvfp4-pack-quantized")

    def quark_weight_spec(prefix: str) -> dict[str, Any] | list[dict[str, Any]]:
        if recipe.get("quant_method") != "quark" or any(
            fnmatch.fnmatch(prefix, pattern) for pattern in recipe.get("exclude") or []
        ):
            return {}
        layers = recipe.get("layer_quant_config") or {}
        layer = next(
            (value for pattern, value in layers.items() if fnmatch.fnmatch(prefix, pattern)),
            recipe.get("global_quant_config") or {},
        )
        return layer.get("weight") or {}

    for name, tensor in list(inventory.items()):
        if not name.endswith((".weight", ".weight_packed")) or tensor.dtype not in {"I8", "U8", "I32", "U32"}:
            continue
        prefix = name.removesuffix("_packed").removesuffix(".weight")
        scale = next((inventory[n] for n in (prefix + ".scale", prefix + ".weight_scale") if n in inventory), None)
        weight_specs = quark_weight_spec(prefix)
        weight_spec = (weight_specs[0] if weight_specs else {}) if isinstance(weight_specs, list) else weight_specs
        quark_nvfp4 = (
            isinstance(weight_specs, list)
            and len(weight_specs) == 2
            and weight_spec.get("dtype") == "fp4"
            and weight_spec.get("group_size") == 16
            and weight_specs[1].get("dtype") == "fp8_e4m3"
            and weight_specs[1].get("is_scale_quant")
        )
        quark_mxfp4 = weight_spec.get("dtype") == "fp4" or (
            weight_spec.get("dtype") == "mx" and weight_spec.get("mx_element_dtype") == "fp4"
        )
        logical_shape: tuple[int, ...] | None = tensor.shape
        if name.endswith(".weight_packed"):
            logical_shape = None
            packed_shape = shapes.get(prefix + ".weight_shape")
            if packed_shape and all(dim > 0 for dim in packed_shape) and len(packed_shape) == len(tensor.shape):
                if packed_shape[:-1] == tensor.shape[:-1] and 0 < packed_shape[-1] <= tensor.shape[-1] * 8:
                    logical_shape = packed_shape
        mxfp4 = scale is not None and _is_mxfp4_source_pattern(
            tensor.dtype,
            scale.dtype,
            tensor.shape,
            scale.shape,
            mxfp4_recipe=quark_mxfp4 or (compressed_mxfp4 and name.endswith(".weight_packed")),
        )
        nvfp4 = (
            tensor.dtype == "U8"
            and (quark_nvfp4 or (name.endswith(".weight_packed") and source_nvfp4))
            and scale is not None
            and scale.dtype == "F8_E4M3"
            and len(tensor.shape) >= 2
            and tensor.shape[:-1] == scale.shape[:-1]
            and tensor.shape[-1] == scale.shape[-1] * 8
        )
        fp4_shape = (*tensor.shape[:-1], tensor.shape[-1] * 2)
        mode = None
        if (mxfp4 or nvfp4) and (
            logical_shape is None or not name.endswith(".weight_packed") or logical_shape == fp4_shape
        ):
            logical_shape = fp4_shape
            mode = "mxfp4" if mxfp4 else "nvfp4"
        inventory[name] = replace(tensor, logical_shape=logical_shape, quantization_mode=mode)
    return inventory


def estimate_model_weight_bytes(
    model_path: str, element_size: int = 2, *, storage_mode: Literal["stored", "restored"] = "restored"
) -> int:
    """Estimate checkpoint storage without reading weight payloads.

    :param str model_path: Local safetensors checkpoint directory.
    :param int element_size: Bytes per restored floating-point element.
    :param str storage_mode: ``stored`` counts serialized payload bytes; ``restored``
        counts logical tensors in the compute dtype, preserving larger scalar types.
        Loader-specific resident memory is a separate policy.
    :return: Estimated bytes, or zero when no safetensors are available.
    :rtype: int
    :raises ValueError: If the mode or a packed layout is unknown.
    """
    if storage_mode not in {"stored", "restored"}:
        raise ValueError(f"Unknown storage_mode: {storage_mode}")
    inventory = read_checkpoint_inventory(model_path)
    return sum(
        t.stored_bytes if storage_mode == "stored" else t.restored_bytes(element_size) for t in inventory.values()
    )


def _is_mxfp4_source_pattern(
    weight_dtype_str: str | None,
    scale_dtype_str: str | None,
    weight_shape: tuple[int, ...] | None,
    scale_shape: tuple[int, ...] | None,
    *,
    mxfp4_recipe: bool = False,
) -> bool:
    """Recognize packed FP4 bytes and sibling E8M0 scales for logical 1x32 blocks."""
    return (
        weight_dtype_str in {"I8", "U8"}
        and (scale_dtype_str == "F8_E8M0" or (mxfp4_recipe and scale_dtype_str == "U8"))
        and weight_shape is not None
        and scale_shape is not None
        and len(weight_shape) >= 2
        and weight_shape[:-1] == scale_shape[:-1]
        and weight_shape[-1] == scale_shape[-1] * 16
    )


def has_packed_mxfp4_source(model_path: str) -> bool:
    """Inspect safetensors headers for packed MXFP4 supported by FP8 source recovery.

    :param str model_path: Local checkpoint directory.
    :return: Whether a shard contains a packed weight and its sibling scale.
    :rtype: bool
    """
    source = Path(model_path)
    index = source / "model.safetensors.index.json"
    if index.is_file():
        with index.open(encoding="utf-8") as index_file:
            weight_map = json.load(index_file)["weight_map"]
        paths = {
            source / filename
            for name, filename in weight_map.items()
            if name.endswith(".weight") and weight_map.get(name.removesuffix(".weight") + ".scale") == filename
        }
    else:
        paths = set(source.glob("*.safetensors"))
    for path in sorted(paths):
        with safe_open(str(path), framework="pt") as shard:  # type: ignore[no-untyped-call]
            names = set(shard.keys())
            for name in names:
                scale_name = name.removesuffix(".weight") + ".scale"
                if not name.endswith(".weight") or scale_name not in names:
                    continue
                weight, scale = shard.get_slice(name), shard.get_slice(scale_name)
                if _is_mxfp4_source_pattern(
                    weight.get_dtype(), scale.get_dtype(), tuple(weight.get_shape()), tuple(scale.get_shape())
                ):
                    return True
    return False


def iter_layer_indices(tensor_names: set[str], model_decoder_layers: str) -> list[int]:
    """Discover decoder layer indices from tensor names, model-free.

    Looks for names beginning with ``"<model_decoder_layers>.<int>."`` and returns the
    sorted unique integer indices.

    :param set[str] tensor_names: Tensor names present in the checkpoint.
    :param str model_decoder_layers: Dotted prefix of the decoder layer container
        (e.g. ``"model.layers"``).

    :return: Sorted unique decoder layer indices.
    :rtype: list[int]
    """
    prefix = model_decoder_layers + "."
    indices: set[int] = set()
    for name in tensor_names:
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix) :]
        head = rest.split(".", 1)[0]
        if head.isdigit():
            indices.add(int(head))
    return sorted(indices)


def match_modules(pattern: str, module_names: set[str]) -> list[str]:
    """Return module names in ``module_names`` matching ``pattern``.

    ``pattern`` may be a plain name or an ``fnmatch`` glob (e.g. MoE
    ``"...experts.*.down_proj"``). A plain name matches only itself.

    :param str pattern: Plain module name or ``fnmatch`` glob.
    :param set[str] module_names: Candidate module names.

    :return: Sorted matching module names (a plain name yields at most one entry).
    :rtype: list[str]
    """
    if any(ch in pattern for ch in "*?["):
        return sorted(name for name in module_names if fnmatch.fnmatch(name, pattern))
    return [pattern] if pattern in module_names else []
