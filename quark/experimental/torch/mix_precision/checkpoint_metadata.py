#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Checkpoint facts for QConfig and roofline, without a Transformers model."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from quark.experimental.torch.roofline.model import (
    AttentionOpMeta,
    ExpertProjectionMeta,
    LinearOpMeta,
    ModelPerfMeta,
    MoeOpMeta,
    _compressed_mla_geometry,
    _kv_geometry_from_config,
    _resolve_native_dtype_bytes,
    _routed_expert_scope,
    _unwrap_text_config,
)
from quark.torch.quantization.file2file_quantization import _is_linear_weight_tensor
from quark.torch.quantization.file2file_utils import read_checkpoint_inventory
from quark.torch.utils.llm.config import get_quantization_config

from .utils import categorize_layer_names


def checkpoint_source_stamp(model_path: str) -> list[list[str | int]]:
    """Bind reusable facts to local config/index/shard metadata, without reading weights."""
    source = Path(model_path)
    if not source.is_dir():
        return []
    paths = set(source.glob("*.safetensors"))
    if (source / "config.json").is_file():
        paths.add(source / "config.json")
    index = source / "model.safetensors.index.json"
    if index.is_file():
        paths.add(index)
        paths.update(source / name for name in json.loads(index.read_text())["weight_map"].values())
    return [[str(path.relative_to(source)), path.stat().st_size, path.stat().st_mtime_ns] for path in sorted(paths)]


@dataclass(frozen=True)
class CheckpointMetadata:
    """Authoritative logical projections and their existing roofline geometry."""

    source_path: str
    config: dict[str, Any]
    partition_layers: dict[str, set[str]]
    excluded_layers: tuple[str, ...]
    roofline_meta: ModelPerfMeta | None
    supports_fp8_kv: bool
    module_types: dict[str, tuple[str, ...]] = field(default_factory=dict)
    expert_groups: tuple[tuple[str, ...], ...] = ()
    performance_unavailable_reason: str = ""

    def __post_init__(self) -> None:
        # Read legacy preparations once without keeping runtime consumers tied to roofline.
        if not self.module_types and self.roofline_meta is not None:
            types = {name: op.module_type_names for op in self.roofline_meta.linear_ops for name in op.module_names}
            types.update(
                (p.config_name, p.module_type_names) for op in self.roofline_meta.moe_ops for p in op.projections
            )
            object.__setattr__(self, "module_types", types)
        if not self.expert_groups and self.roofline_meta is not None:
            object.__setattr__(
                self,
                "expert_groups",
                tuple(tuple(p.config_name for p in op.projections) for op in self.roofline_meta.moe_ops),
            )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["partition_layers"] = {key: sorted(names) for key, names in self.partition_layers.items()}
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CheckpointMetadata:
        meta = value.get("roofline_meta")
        if meta is not None:
            meta = dict(meta)
            meta["linear_ops"] = tuple(
                LinearOpMeta(
                    **{
                        **op,
                        "module_names": tuple(op["module_names"]),
                        "module_type_names": tuple(op["module_type_names"]),
                    }
                )
                for op in meta["linear_ops"]
            )
            meta["moe_ops"] = tuple(
                MoeOpMeta(
                    **{
                        **op,
                        "projections": tuple(
                            ExpertProjectionMeta(
                                **{**projection, "module_type_names": tuple(projection["module_type_names"])}
                            )
                            for projection in op["projections"]
                        ),
                    }
                )
                for op in meta["moe_ops"]
            )
            meta["attention_ops"] = tuple(AttentionOpMeta(**op) for op in meta["attention_ops"])
            meta["attention_kv_names"] = tuple(tuple(names) for names in meta["attention_kv_names"])
        return cls(
            value["source_path"],
            value["config"],
            {key: set(names) for key, names in value["partition_layers"].items()},
            tuple(value["excluded_layers"]),
            ModelPerfMeta(**meta) if meta is not None else None,
            value["supports_fp8_kv"],
            {name: tuple(types) for name, types in value.get("module_types", {}).items()},
            tuple(tuple(group) for group in value.get("expert_groups", ())),
            value.get("performance_unavailable_reason", ""),
        )

    @classmethod
    def from_checkpoint(cls, model_path: str, *, adapter_path: str = "") -> CheckpointMetadata:
        from .checkpoint_adapter import converted_projection_shapes, resolve_checkpoint_layout

        source = Path(model_path).resolve()
        raw_config, converters, partition_patterns = resolve_checkpoint_layout(str(source), adapter_path)
        cfg = _unwrap_text_config(raw_config)
        geo = _kv_geometry_from_config(cfg)
        inventory = read_checkpoint_inventory(str(source))
        source_recipe = get_quantization_config(raw_config) or {}
        # Known converter operations supply the same logical expert names used
        # by direct_quantize_checkpoint. Rank alone never identifies an expert.
        projections: dict[str, tuple[tuple[int, int], float, str]] = {}
        consumed: set[str] = set()
        excluded = []
        for key, tensor in inventory.items():
            is_weight = key.endswith((".weight", ".weight_packed"))
            matches = [
                item for item in converters if len(item.source_patterns) == 1 and key.endswith(item.source_patterns[0])
            ]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous checkpoint conversion: {key}")
            converter = matches[0] if matches else None
            if not is_weight and converter is None:
                if _routed_expert_scope(key) is not None and re.search(
                    r"(?:^|\.)(?:gate_up_proj|down_proj|w13|w[123])(?:_weight)?$",
                    key,
                ):
                    raise ValueError(f"No existing file-to-file mapping for expert tensor: {key}")
                continue
            name = key.removesuffix("_packed").removesuffix(".weight")
            shape = tensor.logical_shape
            if shape is None:
                raise ValueError(f"Unknown packed projection layout: {key}")
            mode = (
                "quark"
                if source_recipe.get("quant_method") == "quark"
                else (
                    tensor.quantization_mode
                    if tensor.quantization_mode is not None
                    else "fp8"
                    if tensor.dtype in {"F8_E4M3", "F8_E5M2", "F8_E4M3FNUZ", "F8_E5M2FNUZ"}
                    else "native"
                    if tensor.dtype in {"F64", "F32", "F16", "BF16"}
                    else "unknown"
                )
            )
            if mode == "unknown":
                raise ValueError(f"Unknown source projection datatype: {key} ({tensor.dtype})")
            bpe = tensor.stored_bytes / math.prod(shape) if math.prod(shape) else 0
            if converter is not None:
                if len(shape) == 3 and shape[0] != geo["num_experts"]:
                    raise ValueError(f"Fused expert geometry disagrees with config: {key}")
                for target, logical_shape in converted_projection_shapes(key, shape, converter).items():
                    target = target.removesuffix(".weight")
                    if target in projections or (target + ".weight" in inventory and target + ".weight" != key):
                        raise ValueError(f"Conflicting converted projection: {target}")
                    projections[target] = (logical_shape, bpe, mode)
                consumed.add(key)
            elif len(shape) == 2 and _is_linear_weight_tensor(name + ".weight"):
                projections[name] = ((shape[0], shape[1]), bpe, mode)
            elif is_weight:
                if _routed_expert_scope(name) is not None:
                    raise ValueError(f"No existing file-to-file mapping for expert tensor: {key}")
                excluded.append(name)
        # Classification uses the existing rules for supported projection names.
        all_partitions = categorize_layer_names(list(projections), raw_config, cfg.get("model_type"), [])
        for name in projections:
            matched = [
                partition
                for partition, patterns in partition_patterns.items()
                if any(fnmatchcase(name, pattern) for pattern in patterns)
            ]
            if len(matched) > 1:
                raise ValueError(f"Ambiguous projection partition: {name}")
            if matched:
                for names in all_partitions.values():
                    names.discard(name)
                all_partitions.setdefault(matched[0], set()).add(name)
        labels = {name: partition for partition, names in all_partitions.items() for name in names}
        if not labels:
            raise ValueError("Checkpoint has no recognized decoder projections")
        tied_embedding = None
        if not any(name == "lm_head" or name.endswith(".lm_head") for name in projections) and cfg.get(
            "tie_word_embeddings"
        ):
            embeddings = [(name, tensor) for name, tensor in inventory.items() if name.endswith("embed_tokens.weight")]
            if len(embeddings) != 1 or len(embeddings[0][1].shape) != 2:
                raise ValueError("Cannot bind tied lm_head to an unambiguous token embedding")
            tied_embedding, tensor = embeddings[0]
            projections["lm_head"] = (
                (tensor.shape[0], tensor.shape[1]),
                tensor.stored_bytes / math.prod(tensor.shape),
                "native",
            )
        linear_ops = []
        experts: dict[str, list[ExpertProjectionMeta]] = defaultdict(list)
        counts: dict[str, int] = defaultdict(int)
        byte_counts: dict[str, int] = defaultdict(int)
        for name, (shape, bpe, mode) in projections.items():
            partition = labels.get(name, "other")
            numel = math.prod(shape)
            counts[partition] += numel
            byte_counts[partition] += round(numel * bpe)
            if partition == "routed_moe":
                scope = _routed_expert_scope(name)
                if scope is None or min(geo["num_experts"], geo["experts_per_tok"], geo["moe_intermediate_size"]) <= 0:
                    raise ValueError(f"Incomplete routed expert geometry: {name}")
                experts[scope].append(ExpertProjectionMeta(name, name, numel, bpe, native_quant_mode=mode))
            else:
                linear_ops.append(
                    LinearOpMeta(
                        name.rsplit(".", 1)[-1],
                        partition,
                        shape[1],
                        shape[0],
                        bpe,
                        native_quant_mode=mode,
                        module_names=(name,),
                    )
                )
            weight_key = next((key for key in (name + ".weight", name + ".weight_packed") if key in inventory), None)
            if weight_key is not None:
                consumed.add(weight_key)
        layer_indices = {
            int(match[1]) for name in projections if (match := re.search(r"(?:^|\.)layers\.(\d+)\.", name))
        }
        if cfg.get("layer_types") and layer_indices != set(range(len(cfg["layer_types"]))):
            raise ValueError("Checkpoint full-attention geometry cannot be bound to its decoder")
        module_types = {name: op.module_type_names for op in linear_ops for name in op.module_names}
        module_types.update((p.config_name, p.module_type_names) for items in experts.values() for p in items)
        expert_groups = tuple(tuple(p.config_name for p in items) for _, items in sorted(experts.items()))
        performance_unavailable_reason = ""
        layer_types = cfg.get("layer_types") or ["full_attention"] * geo["layers"]
        attention_ops: list[AttentionOpMeta] = []
        meta = None
        try:
            if (
                min(geo["hidden"], geo["layers"], geo["num_attention_heads"], geo["head_dim"]) <= 0
                or layer_indices != set(range(geo["layers"]))
                or len(layer_types) != geo["layers"]
            ):
                raise ValueError("Checkpoint full-attention geometry cannot be bound to its decoder")
            groups = {
                name.rsplit(".", 1)[0]
                for name in all_partitions.get("self_attn", set())
                if re.search(r"(?:^|\.)layers\.\d+\.", name)
            }
            for name in sorted(groups):
                index = int(re.search(r"(?:^|\.)layers\.(\d+)\.", name)[1])
                if layer_types[index] != "full_attention":
                    continue
                k, v = name + ".k_proj", name + ".v_proj"
                if k not in projections or v not in projections:
                    shared = next(
                        (
                            name + "." + suffix
                            for suffix in ("qkv_proj", "query_key_value")
                            if name + "." + suffix in projections
                        ),
                        None,
                    )
                    if shared:
                        k = v = shared
                    elif cfg.get("attention_k_eq_v") and k in projections:
                        v = k
                    elif name + ".kv_a_proj_with_mqa" in projections:
                        k = v = name + ".kv_a_proj_with_mqa"
                    else:
                        raise ValueError(f"No unambiguous K/V sources for attention: {name}")
                mla = _compressed_mla_geometry(
                    None,
                    cfg,
                    lambda suffix, prefix=name: (
                        tuple(reversed(projections[prefix + "." + suffix][0]))
                        if prefix + "." + suffix in projections
                        else None
                    ),
                )
                if (cfg.get("qk_nope_head_dim") or cfg.get("qk_rope_head_dim")) and not mla:
                    raise ValueError(f"Unsupported MLA geometry: {name}")
                attention_ops.append(
                    AttentionOpMeta(
                        name,
                        index,
                        geo["num_attention_heads"],
                        geo["num_attention_heads"] if mla else geo["num_kv_heads"],
                        geo["qk_head_dim"],
                        geo["v_head_dim"],
                        k,
                        v,
                        **mla,
                    )
                )
            expected_layers = {index for index, layer_type in enumerate(layer_types) if layer_type == "full_attention"}
            if (
                len(attention_ops) != len(expected_layers)
                or {op.layer_index for op in attention_ops} != expected_layers
            ):
                raise ValueError("Checkpoint full-attention geometry cannot be bound to its decoder")
            meta = ModelPerfMeta(
                native_dtype_bytes=_resolve_native_dtype_bytes(cfg),
                num_layers=geo["layers"],
                hidden_size=geo["hidden"],
                num_kv_heads=geo["num_kv_heads"],
                head_dim=geo["head_dim"],
                full_attn_layers=len(attention_ops),
                self_attn_numel=counts["self_attn"],
                linear_attn_numel=counts["linear_attn"],
                mlp_dense_numel=counts["dense_mlp"],
                moe_expert_numel=counts["routed_moe"],
                self_attn_bytes_native=byte_counts["self_attn"],
                linear_attn_bytes_native=byte_counts["linear_attn"],
                mlp_dense_bytes_native=byte_counts["dense_mlp"],
                moe_expert_bytes_native=byte_counts["routed_moe"],
                other_bytes_native=byte_counts["other"]
                + sum(t.stored_bytes for key, t in inventory.items() if key not in consumed and key != tied_embedding),
                num_experts=geo["num_experts"],
                experts_per_tok=geo["experts_per_tok"],
                shared_expert_numel=counts["shared_expert"],
                shared_expert_bytes_native=byte_counts["shared_expert"],
                num_attention_heads=geo["num_attention_heads"],
                moe_intermediate_size=geo["moe_intermediate_size"],
                moe_layers=len(experts),
                qk_head_dim=geo["qk_head_dim"],
                v_head_dim=geo["v_head_dim"],
                linear_attn_layers=geo["linear_attn_layers"],
                linear_num_key_heads=geo["linear_num_key_heads"],
                linear_num_value_heads=geo["linear_num_value_heads"],
                linear_key_head_dim=geo["linear_key_head_dim"],
                linear_value_head_dim=geo["linear_value_head_dim"],
                linear_ops=tuple(linear_ops),
                moe_ops=tuple(
                    MoeOpMeta(
                        name,
                        tuple(items),
                        geo["num_experts"],
                        geo["experts_per_tok"],
                        geo["hidden"],
                        geo["moe_intermediate_size"],
                    )
                    for name, items in sorted(experts.items())
                ),
                attention_ops=tuple(attention_ops),
                attention_kv_names=tuple((op.k_proj_name, op.v_proj_name) for op in attention_ops),
                source_quant_config=cfg.get("quantization_config")
                if source_recipe.get("quant_method") == "quark"
                else None,
            )
        except ValueError as error:
            # Projection/mapping validation already succeeded. No guessed geometry.
            performance_unavailable_reason = str(error)
        return cls(
            str(source),
            raw_config,
            all_partitions,
            tuple(sorted(set(excluded))),
            meta,
            meta is not None and not any(op.kv_lora_rank for op in attention_ops),
            module_types,
            expert_groups,
            performance_unavailable_reason,
        )
