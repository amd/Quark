# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exact checkpoint export plans, independent of an inference engine or search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .checkpoint_adapter import checkpoint_adapter_hash
from .checkpoint_metadata import CheckpointMetadata, checkpoint_source_stamp
from .config import MixPrecisionConfig, QuantConfig, is_native_mode
from .searcher import ConfigSearcher
from .switcher import needs_calibration


@dataclass(frozen=True)
class ExportPlan:
    source: str
    source_stamp: list[list[str | int]]
    metadata: CheckpointMetadata
    recipe: QuantConfig
    route: dict[str, Any]
    role: str
    adapter_path: str = ""
    adapter_hash: str = ""

    @classmethod
    def independent(
        cls, source: str, config: MixPrecisionConfig, *, prepared_search: dict[str, Any] | None = None
    ) -> ExportPlan:
        """Export the initial recipe, preserving any matched search preparation."""
        from .quantizer import (
            MixPrecisionQuantizer,
            _resolve_partition_source_weight_bitwidths,
            _resolve_source_weight_bitwidths_by_layer,
        )
        from .run_helpers import (
            _find_hardware_start_config,
            _get_hardware_search_policy,
            compute_and_display_roofline,
        )
        from .utils import categorize_layers

        quantizer = MixPrecisionQuantizer(config)
        start_index = ((prepared_search or {}).get("temporary_start") or {}).get("index")
        preferred = None
        if prepared_search is not None:
            quantizer.prepare_search(
                source,
                prepared_search["input_runtime_args"],
                prepared_search=prepared_search,
                require_match=True,
            )
            if start_index is None:
                raise ValueError("no_requested_recipe: initial recipe requires calibration or is unavailable")
            metadata = CheckpointMetadata.from_dict(prepared_search["metadata"])
            preferred = prepared_search["configs"][start_index]
            candidates = [preferred]
        else:
            metadata = CheckpointMetadata.from_checkpoint(source, adapter_path=config.checkpoint_adapter_path)
            partitions = categorize_layers(metadata, exclude_patterns=config.exclude_patterns)
            floors = _resolve_source_weight_bitwidths_by_layer(metadata, source, partitions)
            partition_floors = _resolve_partition_source_weight_bitwidths(metadata, source, partitions, floors)
            searcher = ConfigSearcher(
                search_config=config._build_search_config(),
                hardware=config.hardware_target,
                available_partitions=set(partitions),
                source_weight_bitwidth=partition_floors,
            )
            candidates = searcher.generate_sorted_configs()
        candidates = [
            recipe
            for recipe in candidates
            if not needs_calibration(recipe)
            and recipe.get("kv_cache_mode", "native") == "native"
            and any(key.endswith("_mode") and not is_native_mode(value) for key, value in recipe.items())
        ]
        if not candidates:
            raise ValueError("no_requested_recipe: initial recipe must be calibration-free, quantized, with native KV")
        quantizer.model_path = source
        route = {"file2file": True, "reason": "Day 0 independent checkpoint export"}
        quantizer.prepare_export(source, model=metadata, export_route=route)
        compatible = quantizer.filter_export_configs(candidates, model=metadata)
        if not compatible:
            raise ValueError("mapping_unavailable: initial recipe has no validated file-to-file mapping")
        recipe = preferred
        if recipe is None:
            # Standalone export uses the same hardware anchor as search, without an inference engine.
            policy = _get_hardware_search_policy(config.hardware_target)
            scores = None
            if metadata.roofline_meta is not None:
                scores = compute_and_display_roofline(
                    compatible,
                    model=metadata,
                    gpu_type=policy.gpu_type,
                    num_gpus=1,
                    exclude_patterns=config.exclude_patterns,
                    roofline_meta=metadata.roofline_meta,
                )
            index = _find_hardware_start_config(
                compatible,
                scores,
                policy.anchor_mode,
                other_layer_mode=policy.other_layer_mode,
            )
            recipe = compatible[index]
        return cls(
            source,
            checkpoint_source_stamp(source),
            metadata,
            dict(recipe),
            route,
            "temporary_start",
            config.checkpoint_adapter_path,
            checkpoint_adapter_hash(config.checkpoint_adapter_path),
        )

    def validate(self, source: str | None = None, adapter_path: str | None = None) -> None:
        """Verify bound facts against the source and adapter actually used."""
        if checkpoint_source_stamp(self.source if source is None else source) != self.source_stamp:
            raise ValueError("export plan source changed")
        if checkpoint_adapter_hash(self.adapter_path if adapter_path is None else adapter_path) != self.adapter_hash:
            raise ValueError("export plan adapter changed")

    def bind(self, quantizer: Any) -> None:
        """Bind the same verified facts for standard and independent exporters."""
        self.validate()
        quantizer.model_path = self.source
        quantizer._export_plan = self
