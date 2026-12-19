#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark Exporting and Importing API for PyTorch."""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from tqdm import tqdm

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QConfig

from quark.common.utils.import_utils import (
    is_accelerate_available,
    is_diffusers_available,
    is_gguf_available_and_minimum_version,
    is_safetensors_available,
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)
from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.rotation.rotation import RotationProcessor
from quark.torch.export.config.config import JsonExporterConfig
from quark.torch.export.constants import QUARK_WEIGHT_CONVERSIONS
from quark.torch.export.functional import add_functional_parameter_export_state
from quark.torch.export.gguf_export.fake_quant_layout import (
    ColumnOrderedGgufFakeQuantize,
    align_gguf_fake_quantization,
)
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.export.main_export.model_post_process import ModelPostProcessor
from quark.torch.export.main_export.quant_config_parser import QuantConfigParser, get_layer_quant_config
from quark.torch.export.main_import.pretrained_config import PretrainedConfig
from quark.torch.export.nn.modules.qparamslinear import QParamsLinear, QParamsLinearWithRotation
from quark.torch.export.onnx import convert_model_to_uint4_int4, export_onnx_model_optimization
from quark.torch.export.safetensors import _load_weights_from_safetensors, export_hf_model
from quark.torch.export.utils import (
    _build_quantized_model,
    _checkpoint_names_to_module_names,
    _convert_quantized_model,
    _exports_checkpoint_names,
    _fix_loaded_weights_key_mismatch,
    _fix_state_dict_key_on_save,
    _fused_quantizer_renamings,
    _handle_multi_device_loading,
    _import_conversions,
    _is_fused_quantizer_renaming,
    _keeps_module_names,
    _plain_pattern,
    _recorded_expert_fusion,
    _untie_parameters,
    _use_module_layer_names,
    get_state_dict_for_export,
    restore_aux_files,
)
from quark.torch.quantization.config.type import QuantizationMode
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.inverse_quantizer import is_prequantized_linear
from quark.torch.quantization.model_transformation import (
    export_cache_state_dict_from_model,
    import_model_with_cache_from_safetensors,
)
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize, ScaledFakeQuantize
from quark.torch.utils import getattr_recursive, setattr_recursive

if is_gguf_available_and_minimum_version():
    from quark.torch.export.gguf_export.api import convert_exported_model_to_gguf
    from quark.torch.export.gguf_export.config_driven_model_writer import (
        ConfigDrivenModelWriter,
        register_architecture_configs,
    )
    from quark.torch.export.gguf_export.gguf_model_writer import GGUF_DTYPE_TO_GGML_TYPE
if is_transformers_available():
    from transformers import PreTrainedModel
    from transformers.modeling_utils import _get_tied_weight_keys
if is_transformers_available() and is_transformers_version_higher_or_equal("4.99"):
    from transformers.core_model_loading import WeightRenaming
else:
    WeightRenaming = None  # type: ignore[assignment]
if is_accelerate_available():
    from accelerate import dispatch_model
    from accelerate.hooks import add_hook_to_module
    from accelerate.utils import infer_auto_device_map
if is_diffusers_available() or TYPE_CHECKING:
    from diffusers import ModelMixin
if is_safetensors_available():
    from safetensors.torch import save_file

from quark.torch.utils.accelerate_helper import clone_align_devices_hook
from quark.torch.utils.llm.device_mapping import create_auto_adjusted_device_map

__all__ = [
    "export_safetensors",
    "export_onnx",
    "export_gguf",
    "align_gguf_fake_quantization",
    "import_model_from_safetensors",
    "save_params",
]

logger = ScreenLogger(__name__)


def _get_submodule_or_none(model: nn.Module, module_path: str) -> nn.Module | None:
    """Resolve a dotted submodule path without raising exceptions.

    Works with nested modules and ModuleList entries (numeric names).
    Returns None if any segment is missing.
    """
    cur: nn.Module = model
    for part in module_path.split("."):
        modules = getattr(cur, "_modules", None)
        if not isinstance(modules, dict) or part not in modules:
            return None
        cur = modules[part]
    return cur


def _warn_if_awq_export_keys_are_corrupted() -> None:
    """Warn that AWQ ``real_quantized`` export writes corrupted quantizer key names.

    transformers 5.6.0 reversed the rename order in ``core_model_loading.revert_weight_conversion``,
    so the broad ``weight`` -> ``qweight`` entry now runs before the specific ``weight_quantizer.*``
    ones and rewrites their output a second time. Tracked in huggingface/transformers#46650; the
    quark-side fix is to move the AWQ save path off the reverse rename.
    """
    if not is_transformers_version_higher_or_equal("5.6.0"):
        return
    logger.warning(
        "AWQ real_quantized export on transformers>=5.6 has a known key-name corruption: "
        "quantizer scales/zero_points are written as 'qscales'/'qqzeros' instead of "
        "'scales'/'qzeros', producing a checkpoint that downstream loaders may not read "
        "correctly. This is a tracked regression (huggingface/transformers#46650); if you "
        "need a correct AWQ checkpoint, export on transformers<5.6 for now."
    )


# ``from_pretrained`` records a rename such as ``block_sparse_moe`` -> ``mlp`` for every module.
# Reversing it renames dense MLP and vision ``mlp`` tensors too, so it is narrowed to the MoE blocks.
_SEGMENT_RENAME = re.compile(r"\\\.(\w+)\\\.")


def _like(conversion: Any, recorded: Any) -> Any:
    """Give ``conversion`` the scope of the recorded conversion it replaces."""
    conversion.scope_prefix = recorded.scope_prefix
    conversion.base_model_prefix = recorded.base_model_prefix
    return conversion


def _moe_block_members(
    model: nn.Module, conversions: list[Any], container: str, block_name: str
) -> tuple[list[str], list[str]]:
    """Return the sub-module and tensor names that sit directly in a MoE block in the checkpoint.

    A MoE block is a module called ``block_name`` that has a ``container`` child (the experts). A
    tensor that another recorded rename moves into a sub-module (``\\.e_score_correction_bias`` ->
    ``\\.gate\\.e_score_correction_bias`` for MiniMax-M3) sits directly in the block in the checkpoint.
    """
    modules: set[str] = set()
    tensors: set[str] = set()
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] == block_name and container in module._modules:
            modules.update(child for child, _ in module.named_children())
            tensors.update(
                tensor for tensor, _ in (*module.named_parameters(recurse=False), *module.named_buffers(recurse=False))
            )
    for conversion in conversions:
        sources = getattr(conversion, "_original_source_patterns", None) or []
        targets = getattr(conversion, "_original_target_patterns", None) or []
        if isinstance(conversion, WeightRenaming) and len(sources) == len(targets) == 1:
            leaf = _plain_pattern(sources[0])
            if any(_plain_pattern(targets[0]) == f"{module}.{leaf}" for module in modules):
                tensors.add(leaf)
    return sorted(modules), sorted(tensors)


def _scope_recorded_moe_renames(model: nn.Module, conversions: list[Any]) -> list[Any]:
    """Keep a recorded ``{moe}`` -> ``{block}`` rename from matching dense and vision MLP tensors on save.

    The tensors that sit directly in a MoE block are read from the model, and the block is found
    through the experts container of the recorded expert fusion. Without a recorded fusion the
    conversions are returned unchanged. The scope is by name: a dense MLP whose sub-module has the
    same name as one in a MoE block is still renamed.
    """
    container, _ = _recorded_expert_fusion(conversions)
    if WeightRenaming is None or not container:
        return list(conversions)

    scoped: list[Any] = []
    for conversion in conversions:
        sources = getattr(conversion, "_original_source_patterns", None)
        targets = getattr(conversion, "_original_target_patterns", None)
        source = _SEGMENT_RENAME.fullmatch(sources[0]) if sources and len(sources) == 1 else None
        target = _SEGMENT_RENAME.fullmatch(targets[0]) if targets and len(targets) == 1 else None
        if not (isinstance(conversion, WeightRenaming) and source and target):
            scoped.append(conversion)
            continue
        # Dots stay escaped in the target so the reversed pattern cannot treat them as wildcards.
        # A module name is followed by ``.``, so ``gate`` matches ``gate.weight`` and not ``gate_proj``.
        modules, tensors = _moe_block_members(model, conversions, container, target.group(1))
        renames = [(rf"\.{source.group(1)}\.({'|'.join(modules)})\.", rf"\.{target.group(1)}\.\1\.")] if modules else []
        renames += [(rf"\.{source.group(1)}\.{name}", rf"\.{target.group(1)}\.{name}") for name in tensors]
        if not renames:
            scoped.append(conversion)
            continue
        scoped.extend(_like(WeightRenaming(*pair), conversion) for pair in renames)
    return scoped


def _scope_fake_quantized_conversions(model: nn.Module) -> None:
    """Narrow the recorded MoE rename for ``fake_quantized`` export, which keeps the recorded conversions.

    Without it, ``save_pretrained`` writes a dense or vision ``mlp`` back as ``block_sparse_moe`` too.
    """
    conversions = getattr(model, "_weight_conversions", None) or []
    if not _keeps_module_names(model) and _exports_checkpoint_names(conversions):
        model._weight_conversions = _scope_recorded_moe_renames(model, conversions)


def _use_awq_weight_conversions(model: nn.Module) -> None:
    """Export AWQ with module names, as on main.

    The recorded conversions are dropped, not extended: the fused dense converter cannot be reversed
    together with the AWQ renames. Reversed with them, its keys come out unprefixed (transformers 5.16.1)
    or as checkpoint names with unsplit scales (5.22.2).
    """
    # Keys are renamed per quantized module in ``apply_export_state_dict_mappings``, so no global renaming
    # rules are registered: transformers would otherwise also rename unquantized weights (``qweight``).
    model._weight_conversions = []


def _extend_weight_conversions(model: nn.Module, quark_conversions: list[Any]) -> None:
    """Append Quark suffix renames after the conversions ``from_pretrained`` recorded.

    When import can undo every recorded conversion (see ``_exports_checkpoint_names``), they are
    kept and ``save_pretrained`` writes the original checkpoint names. The recorded MoE rename is
    narrowed so a dense or vision ``mlp`` is not written back as ``block_sparse_moe``. Any other
    model keeps only the Quark suffix renames and is exported with its module names. So does a model
    quantized on the functional path: it exports each fused expert as ``{experts}.{i}.gate_up_proj``,
    which has no name in the checkpoint. A model listed in ``MODULE_NAME_EXPORT_MODEL_TYPES`` keeps
    module names too.
    """
    quark_ids = {id(conversion) for conversion in quark_conversions}
    recorded = [
        c
        for c in getattr(model, "_weight_conversions", None) or []
        if id(c) not in quark_ids and not _is_fused_quantizer_renaming(c)
    ]
    if (
        _keeps_module_names(model)
        or not _exports_checkpoint_names(recorded)
        or hasattr(model, "functional_quantization_targets")
    ):
        model._weight_conversions = list(quark_conversions)
        return
    model._weight_conversions = [
        *_scope_recorded_moe_renames(model, recorded),
        *quark_conversions,
        *_fused_quantizer_renamings(recorded),
    ]


class BaseExporter(ABC):
    """Base class for all model exporters."""

    def __init__(self, **kwargs: Any) -> None:
        self.output_dir: Path

    @abstractmethod
    def _validate(self) -> None:
        """Validate export parameters and model compatibility."""
        raise NotImplementedError("`_validate` method could not be called directly in BaseExporter")

    @abstractmethod
    def _export_impl(self) -> None:
        """Perform the actual export operation."""
        raise NotImplementedError("`_export_impl` method could not be called directly in BaseExporter")

    def _export(self, *args: Any, **kwargs: Any) -> None:
        """Process the model for validation and export. Sets attributes, validates, and exports."""

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._validate()
        self._export_impl()


class SafetensorsExporter(BaseExporter):
    """Base exporter for Safetensors format."""

    def __init__(
        self,
        model: torch.nn.Module,
        output_dir: Path,
        custom_mode: str,
        weight_format: str,
        pack_method: str,
    ) -> None:
        super().__init__()

        self.model = model
        self.output_dir = output_dir
        self.custom_mode = custom_mode
        self.weight_format = weight_format
        self.pack_method = pack_method

    def _validate(self) -> None:
        """Validate Safetensors export parameters."""
        if self.weight_format not in ["real_quantized", "fake_quantized"]:
            raise ValueError(
                f"Weight_format must be one of `real_quantized`, `fake_quantized` when exporting to safetensors format, got {self.weight_format}."
            )
        if self.pack_method not in ["reorder", "order"]:
            raise ValueError(
                f"Pack_method must be one of `reorder`, `order` when exporting to safetensors format, got {self.pack_method}."
            )

        # Validate that model has quant_config
        if getattr(self.model, "quark_quantized", False) and getattr(self.model, "quant_config", None) is None:
            raise ValueError("Model must have a 'quant_config' attribute if it is quantized with quark.")

        # Validate model type
        if not is_transformers_available() or not isinstance(self.model, PreTrainedModel):
            raise NotImplementedError(
                "Exporting to safetensors format is currently only supported for Transformers models. Please open an issue."
            )

    def _prepare_quantization_config(
        self, quant_config: QConfig, temp_json_config: JsonExporterConfig
    ) -> dict[str, Any]:
        """Prepare quantization configuration. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _prepare_quantization_config")

    def _export_impl(self) -> None:
        """Export model to Safetensors format."""
        # Get quant_config from the model
        quant_config = getattr(self.model, "quant_config", None)

        # Create a copy of the model to avoid modifying the original
        original_config = self.model.config.__dict__.copy()

        # Prepare cache for export if present
        cache_prepared = False
        if quant_config is not None:
            from quark.torch.quantization.model_transformation import prepare_model_for_cache_export

            cache_prepared = prepare_model_for_cache_export(self.model, quant_config)

        # Create temporary config objects for processing
        # If kv_cache is not quantized, there is no need to export kv_cache name.
        kv_cache_group = (
            getattr(quant_config, "kv_cache_group", []) if getattr(quant_config, "kv_cache_quant_config", {}) else []
        )
        temp_json_config = JsonExporterConfig(
            weight_format=self.weight_format,
            pack_method=self.pack_method,
            kv_cache_group=kv_cache_group,
            min_kv_scale=getattr(quant_config, "min_kv_scale", 0.0),
        )

        # Process model before building the config dict below, so preserve-prequantized
        # mutations to `layer_quant_config` / `exclude` land in the saved config.json.
        processor = ModelPostProcessor(
            self.model,
            temp_json_config,
            custom_mode=self.custom_mode,
            output_quant=quant_config is not None and quant_config.global_quant_config.output_tensors is not None,
            quantization_config=quant_config,
        )
        processor.merge_scale()
        processed_model = processor.get_processed_model()

        if quant_config is not None:
            quantization_config_dict = self._prepare_quantization_config(quant_config, temp_json_config)
            self.model.config.update({"quantization_config": quantization_config_dict})

        # Export cache state dict if present
        cache_state_dict = {}
        if cache_prepared and quant_config is not None:
            cache_state_dict = export_cache_state_dict_from_model(self.model, quant_config)
            if cache_state_dict:
                logger.info(f"Including cache quantization state dict with {len(cache_state_dict)} entries")

        # Export using HF format (single call), optionally attach alias-only output scales
        alias_only_cache: dict[str, torch.Tensor] = (
            {k: v for k, v in cache_state_dict.items() if k.endswith(".output_scale")} if cache_state_dict else {}
        )

        inserted_buffers: list[tuple[nn.Module, str]] = []
        if alias_only_cache:
            for full_key, tensor in alias_only_cache.items():
                module_path = full_key.rsplit(".", 1)[0]
                target_module = _get_submodule_or_none(processed_model, module_path)
                if target_module is None:
                    logger.debug(
                        "[CACHE EXPORT] Skipping alias %s because module path %s was not found",
                        full_key,
                        module_path,
                    )
                    continue

                existing_attr = getattr(target_module, "output_scale", None)
                if isinstance(existing_attr, torch.Tensor):
                    with torch.no_grad():
                        existing_attr.copy_(tensor)
                elif existing_attr is None:
                    target_module.register_buffer("output_scale", tensor.clone())
                    inserted_buffers.append((target_module, "output_scale"))
                else:
                    logger.debug(
                        "[CACHE EXPORT] Unable to attach output_scale to %s because attribute already exists",
                        module_path,
                    )
                    continue

        if self.weight_format == "real_quantized":
            # Useful only for Transformers models, see the comment below regarding the serialization keys.
            if is_transformers_version_higher_or_equal("4.99"):
                # like weight_quantizer.0.scale, weight_quantizer.1.scale

                if self.custom_mode == "awq":
                    _warn_if_awq_export_keys_are_corrupted()
                    _use_awq_weight_conversions(processed_model)
                else:
                    _extend_weight_conversions(processed_model, QUARK_WEIGHT_CONVERSIONS)
            else:
                processed_model._fix_state_dict_key_on_save = staticmethod(_fix_state_dict_key_on_save)
        elif is_transformers_version_higher_or_equal("4.99"):
            _scope_fake_quantized_conversions(processed_model)

        export_state_dict = get_state_dict_for_export(processed_model)
        if hasattr(processed_model, "functional_quantization_targets"):
            export_state_dict = add_functional_parameter_export_state(
                model=processed_model,
                state_dict=export_state_dict,
                custom_mode=self.custom_mode,
                pack_method=self.pack_method,
                weight_format=self.weight_format,
            )

        # Export using HF format
        export_hf_model(model=processed_model, export_dir=str(self.output_dir), state_dict=export_state_dict)

        # Restore tokenizer and auxiliary files from the source checkpoint. Tokenizer files are
        # always overwritten to preserve the original format (tools such as maybe_save_preprocessors
        # may have written a re-serialized version with a different tokenizer class). Other
        # auxiliary files are only copied when missing. Best-effort: never fails a successful export.
        restore_aux_files(original_config.get("_name_or_path"), self.output_dir)

        # Clean up any temporary buffers we inserted
        for module, buffer_name in inserted_buffers:
            buffers = getattr(module, "_buffers", None)
            if isinstance(buffers, dict) and buffer_name in buffers:
                del buffers[buffer_name]
            if hasattr(module, buffer_name):
                delattr(module, buffer_name)

        # Reset model config to original state
        self.model.config.__dict__.clear()
        self.model.config.__dict__.update(original_config)

        logger.info(f"Successfully exported model to Safetensors format in {self.custom_mode} mode: {self.output_dir}")


class QuarkSafetensorsExporter(SafetensorsExporter):
    """Exporter for Safetensors format in quark mode."""

    def _validate(self) -> None:
        """Validate quark mode export parameters."""
        super()._validate()
        if self.custom_mode != "quark":
            raise ValueError(f"QuarkSafetensorsExporter only supports custom_mode='quark', got {self.custom_mode}.")

    def _prepare_quantization_config(
        self, quant_config: QConfig, temp_json_config: JsonExporterConfig
    ) -> dict[str, Any]:
        """Prepare quantization configuration for quark mode."""
        quark_quant_config = quant_config.to_dict()
        quantization_config_dict = {}

        # Handle quark mode
        quark_quant_config["export"] = dataclasses.asdict(temp_json_config)
        quantization_config_dict.update(quark_quant_config)
        return quantization_config_dict


class CustomSafetensorsExporter(SafetensorsExporter):
    """Exporter for Safetensors format in custom modes (awq, fp8)."""

    def _validate(self) -> None:
        """Validate custom mode export parameters."""
        super()._validate()
        if self.custom_mode not in ["awq", "fp8"]:
            raise ValueError(
                f"CustomSafetensorsExporter only supports custom_mode in ['awq', 'fp8'], got {self.custom_mode}."
            )

    def _prepare_quantization_config(
        self, quant_config: QConfig, temp_json_config: JsonExporterConfig
    ) -> dict[str, Any]:
        """Prepare quantization configuration for custom modes (awq, fp8)."""
        quark_quant_config = quant_config.to_dict()
        quantization_config_dict = {}
        config_parser = QuantConfigParser(quant_config, temp_json_config)

        # Handle custom modes (awq, fp8)
        custom_config, inferred_custom_mode = config_parser.get_custom_config()
        if inferred_custom_mode != self.custom_mode:
            raise ValueError(
                f"Requested to export the model in the custom mode `{self.custom_mode}`, but the quantization config used does not appear to match with this `custom_mode`."
            )

        if len(custom_config) > 0:
            quantization_config_dict.update(custom_config)
        else:
            quantization_config_dict.update(quark_quant_config)

        # Add export info for HF format
        quantization_config_dict["export"] = dataclasses.asdict(temp_json_config)
        return quantization_config_dict


class DiffusersSafetensorsExporter(BaseExporter):
    """Exporter for diffusers ModelMixin models to safetensors format.

    For ``weight_format="real_quantized"`` the quantized ``QuantLinear``
    modules are first converted to packed :class:`QParamsLinear` (low-precision weights,
    e.g. ``float4_e2m1fn_x2`` for MXFP4) via :class:`ModelPostProcessor` -- the same
    real-quantization the LLM ``QuarkSafetensorsExporter`` uses -- before the diffusers
    ``save_pretrained`` writes the state dict. This makes the on-disk checkpoint carry
    packed low-precision weights (~1/4 the bf16 size) instead of high-precision masters,
    and records ``weight_format``/``pack_method`` in ``config.json`` so the reload path
    (:class:`QuarkDiffusersQuantizer`) can rebuild the matching packed modules.

    Packed output is opt-in here: unlike the LLM exporters, the default is
    ``"fake_quantized"``, because a packed diffusers checkpoint can only be read by a
    Quark that has the packed reload path.
    """

    def __init__(
        self,
        model: ModelMixin,
        output_dir: Path,
        custom_mode: str = "quark",
        weight_format: str = "fake_quantized",
        pack_method: str = "reorder",
    ) -> None:
        super().__init__()
        self.model = model
        self.output_dir = output_dir
        self.custom_mode = custom_mode
        self.weight_format = weight_format
        self.pack_method = pack_method

    def _validate(self) -> None:
        if not is_diffusers_available() or not isinstance(self.model, ModelMixin):
            raise NotImplementedError("DiffusersSafetensorsExporter only supports diffusers ModelMixin models.")
        if self.weight_format not in ["real_quantized", "fake_quantized"]:
            raise ValueError(
                f"weight_format must be one of `real_quantized`, `fake_quantized`, got {self.weight_format}."
            )
        if self.pack_method not in ["reorder", "order"]:
            raise ValueError(f"pack_method must be one of `reorder`, `order`, got {self.pack_method}.")

    def _export_impl(self) -> None:
        quant_config = getattr(self.model, "quant_config", None)

        quantization_config_dict: dict[str, Any] | None = None
        if quant_config is not None:
            temp_json_config = JsonExporterConfig(
                weight_format=self.weight_format,
                pack_method=self.pack_method,
                kv_cache_group=[],
                min_kv_scale=getattr(quant_config, "min_kv_scale", 0.0),
            )
            # Only real_quantized needs a conversion here. fake_quantized is already what
            # the in-memory QuantLinear/QuantConv2d modules serialize -- master weight plus
            # "<layer>._weight_quantizer.*" scales -- so save_pretrained writes it directly
            # and the reload rebuilds the same fake-quant modules.
            if self.weight_format == "real_quantized":
                # _map_to_quark (the reload counterpart) rebuilds packed QParamsLinear for
                # nn.Linear ONLY. Any other quantized module type -- QuantConv2d in UNet
                # diffusers models -- has no packed equivalent and is serialized in the
                # fake-quant layout instead: the master weight plus
                # "<layer>._weight_quantizer.*" scales. The reload rebuilds those
                # quantizers, so such a layer stays quantized, but its weights are not
                # packed and the checkpoint keeps them at full precision.
                unsupported: dict[str, int] = {}
                for _m in self.model.modules():  # type: ignore[union-attr, attr-defined]
                    if isinstance(_m, QuantMixin) and not isinstance(_m, torch.nn.Linear):
                        unsupported[type(_m).__name__] = unsupported.get(type(_m).__name__, 0) + 1
                if unsupported:
                    logger.warning(
                        f"weight_format='real_quantized' packs nn.Linear only; "
                        f"{dict(sorted(unsupported.items()))} are serialized fake-quantized "
                        f"instead (full-precision weights plus scales). They still reload as "
                        f"quantized modules, but the checkpoint is larger than a fully packed "
                        f"one and those layers dequantize on every forward."
                    )
                # Pack QuantLinear -> QParamsLinear as the LLM QuarkSafetensorsExporter
                # does, so save_pretrained writes packed low-precision weights. The packed
                # module exposes a public quantizer, moving the Linear scales to
                # "<layer>.weight_quantizer.scale"; the reload rebuilds that same layout.
                processor = ModelPostProcessor(
                    self.model,
                    temp_json_config,
                    custom_mode=self.custom_mode,
                    output_quant=getattr(getattr(quant_config, "global_quant_config", None), "output_tensors", None)
                    is not None,
                    quantization_config=quant_config,
                )
                processor.merge_scale()
                # get_processed_model mutates self.model in place (setattr_recursive) and
                # returns it, so self.model is now the packed model save_pretrained sees.
                self.model = processor.get_processed_model()  # type: ignore[assignment]
            # Serialize the export block (weight_format/pack_method) into the config so
            # the reload path knows which module layout to rebuild.
            quark_quant_config = quant_config.to_dict()
            quark_quant_config["export"] = dataclasses.asdict(temp_json_config)
            quantization_config_dict = quark_quant_config

        self.model.save_pretrained(self.output_dir)  # type: ignore[operator,attr-defined]
        logger.info(f"Successfully exported diffusers model to {self.output_dir}")

        if quantization_config_dict is not None:
            config_path = self.output_dir / "config.json"
            with open(config_path) as f:
                config = json.load(f)
            config["quantization_config"] = quantization_config_dict
            with open(config_path, "w") as f:
                json.dump(config, f, indent=2)


class OnnxExporter(BaseExporter):
    """Exporter for ONNX format."""

    def __init__(
        self,
        model: torch.nn.Module,
        output_dir: Path,
        input_args: tuple[Any, ...],
        opset_version: int | None,
        input_names: list[str],
        output_names: list[str],
        verbose: bool,
        do_constant_folding: bool,
        operator_export_type: torch.onnx.OperatorExportTypes,
        uint4_int4_flag: bool,
        dynamo: bool = False,
    ) -> None:
        super().__init__()
        # Declare attributes that will be set by _export method

        self.model = model
        self.output_dir = output_dir
        self.input_args = input_args
        self.opset_version = opset_version
        self.input_names = input_names
        self.output_names = output_names
        self.verbose = verbose
        self.do_constant_folding = do_constant_folding
        self.operator_export_type = operator_export_type
        self.uint4_int4_flag = uint4_int4_flag
        self.dynamo = dynamo

    def _validate(self) -> None:
        """Validate ONNX export parameters."""
        # Basic validation - ONNX export is generally more permissive
        if not isinstance(self.input_args, torch.Tensor | tuple):
            raise ValueError("input_args must be a torch.Tensor or tuple")

    def _export_impl(self) -> None:
        """Export model to ONNX format."""
        logger.info("Start exporting quantized onnx model ...")

        # When transformers version in upper than 4.55.0, the use_cache option will cause DynamicCache in ONNX export and failed to export.
        # So we need to disable the use_cache option to avoid DynamicCache in ONNX export.
        if hasattr(self.model, "config"):
            original_use_cache = getattr(self.model.config, "use_cache", None)
            if hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False

        # Enable fake quantization for ONNX export
        for module in self.model.modules():
            if isinstance(module, ScaledFakeQuantize):
                module.disable_observer()
                module.enable_fake_quant()

        # Define output path
        onnx_path = self.output_dir / "quark_model.onnx"

        # Export to ONNX
        try:
            torch.onnx.export(
                self.model.eval(),
                self.input_args,
                str(onnx_path),
                verbose=self.verbose,
                input_names=self.input_names,
                output_names=self.output_names,
                opset_version=self.opset_version,
                do_constant_folding=self.do_constant_folding,
                operator_export_type=self.operator_export_type,
                dynamo=self.dynamo,
            )
        except Exception as e:
            if not self.dynamo:
                raise RuntimeError(
                    f"The ONNX export failed during `torch.onnx.export` call. This could be due to an issue in the model definition not compatible with torch.jit.trace-based ONNX export, or other issues. Consider trying to export using `dynamo=True`, refer to `quark.torch.export.api.export_onnx` API documentation. Error: {e}"
                ) from e
            else:
                raise RuntimeError(
                    f"The ONNX export failed during `torch.onnx.export` call. Consider trying to export using `dynamo=False`, refer to `quark.torch.export.api.export_onnx` API documentation. Error: {e}"
                ) from e

        export_onnx_model_optimization(onnx_path)

        # Handle uint4/int4 conversion if needed
        if self.uint4_int4_flag:
            convert_model_to_uint4_int4(str(onnx_path))
        else:
            logger.info(f"Quantized onnx model exported to {onnx_path} successfully.")

        # restore the use_cache option
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = original_use_cache

        logger.info(f"Successfully exported model to ONNX format: {onnx_path}")


class GgufExporter(BaseExporter):
    """Exporter for GGUF format."""

    def __init__(
        self,
        model: torch.nn.Module,
        output_dir: Path,
        model_type: str,
        tokenizer_path: str | Path,
        architecture_config: str | Path | None = None,
    ) -> None:
        super().__init__()

        self.model = model
        self.output_dir = output_dir
        self.model_type = model_type
        self.tokenizer_path = tokenizer_path
        self.architecture_config = architecture_config
        # Modules whose weight the exporter rearranges before encoding but whose fake quantization is not aligned.
        self._unaligned_modules: list[str] = []

    def _validate(self) -> None:
        """Validate GGUF export parameters."""
        if not self.model_type:
            raise ValueError("model_type must be specified for GGUF export")

        # Check if tokenizer_path is a local path or HuggingFace model name
        if Path(self.tokenizer_path).exists():
            # It's a local path, validate it exists
            actual_tokenizer_path = self.tokenizer_path
        else:
            # Assume it's a HuggingFace model name - let the GGUF converter handle validation
            actual_tokenizer_path = self.tokenizer_path

        self.actual_tokenizer_path = actual_tokenizer_path

        if self.architecture_config is not None:
            register_architecture_configs(self.architecture_config)

    def _planner(self) -> ConfigDrivenModelWriter | None:
        """A writer without files for the architecture of the model if a JSON architecture config describes it."""
        config = getattr(self.model, "config", None)
        if config is None or not is_gguf_available_and_minimum_version():
            return None
        model_config = config.to_dict()
        if not model_config.get("architectures"):
            model_config["architectures"] = [type(self.model).__name__]
        return ConfigDrivenModelWriter.for_model_config(model_config)

    def _pre_encoding_hook(
        self,
    ) -> tuple[
        dict[str, tuple[int, ...]],
        Callable[[list[nn.Module]], tuple[dict[nn.Module, torch.Tensor], Callable[[], None]]],
    ]:
        """
        Prepare the rearrangement of the GGUF-quantized weights whose tensor rules would cut their GGUF blocks apart,
        before they are encoded, like llama.cpp converts a checkpoint before ``llama-quantize`` encodes it. Example: the
        columns of Qwen3.5 ``linear_attn.out_proj`` are reordered by value head (128 values), which cuts the 256-value
        blocks of ``Q4_K`` and the ``IQ2`` formats; the importance vector (imatrix) of the weight follows its columns.

        The returned function is called by the encoder for the modules of one encoding call only. It returns the
        rearranged logical weights of those modules, which the encoder uses instead of their own weights, and a function
        that puts the importance vectors back right after the call. The stored weights are never touched: the logical
        weight of a pre-quantized layer (FP8 with block scales, packed INT4, ...) is its dequantized weight, so its
        stored (rearranged) form would no longer line up with the scales or the packing that dequantize it. The
        rearranged copies live for one call instead of piling up for all the layers of the model.

        :return: The rules applied per weight name (filled while the encoder runs; the writer skips these rules), and
            the function that rearranges the weights of a list of modules and returns them with the function that
            restores the importance vectors.
        """
        applied: dict[str, tuple[int, ...]] = {}
        planner = self._planner()
        names = {module: name for name, module in self.model.named_modules()}

        def prepare(modules: list[nn.Module]) -> tuple[dict[nn.Module, torch.Tensor], Callable[[], None]]:
            logical_weights: dict[nn.Module, torch.Tensor] = {}
            originals: list[tuple[Any, torch.Tensor]] = []

            def restore() -> None:
                for observer, importance in originals:
                    observer.importance = importance

            if planner is None:
                return logical_weights, restore
            try:
                for module in modules:
                    quantizer = getattr(module, "_weight_quantizer", None)
                    if not isinstance(quantizer, NonScaledFakeQuantize) or quantizer.dtype not in GGUF_DTYPES:
                        continue
                    # The rules are written for the logical weight, which is what the encoder encodes.
                    weight = NativeModelInfoBuilder._gguf_weight(module)
                    name = f"{names[module]}.weight"
                    indices = planner.pre_encoding_rules(name, tuple(weight.shape), quantizer.dtype.to_block_size())
                    if not indices:
                        continue
                    if not isinstance(quantizer, ColumnOrderedGgufFakeQuantize):
                        self._unaligned_modules.append(names[module])
                    rearranged, columns = planner.apply_pre_encoding_rules(name, weight, indices)
                    importance = getattr(quantizer.observer, "importance", None)
                    if importance is not None:
                        quantizer.observer.importance = importance[..., columns.to(importance.device)]
                        originals.append((quantizer.observer, importance))
                    logical_weights[module] = rearranged
                    applied[name.replace("language_model.", "")] = indices
            except BaseException:
                # The caller only gets `restore` if this returns, so undo what is done before the error goes on: the
                # model must not keep sliced importance vectors.
                restore()
                raise
            return logical_weights, restore

        return applied, prepare

    def _export_impl(self) -> None:
        """Export model to GGUF format."""
        logger.info("Start exporting GGUF model ...")

        # First export to quark format (JSON + safetensors)
        temp_quark_dir = self.output_dir / "temp_quark_export"
        temp_quark_dir.mkdir(exist_ok=True)

        temp_config = JsonExporterConfig()
        params_dict: dict[str, torch.Tensor] = {}
        # Rules of a configured architecture that would cut GGUF blocks apart are applied to the floating point
        # weights right before they are encoded (and undone right after), see _pre_encoding_hook.
        pre_encoded_rules, prepare_weights = self._pre_encoding_hook()
        builder = NativeModelInfoBuilder(model=self.model, config=temp_config, prepare_weights=prepare_weights)
        for module in self.model.modules():
            if builder._is_gguf_weight(module) and getattr(module, "weight", None) is not None:
                dtype = module.weight_qspec.dtype
                if dtype not in GGUF_DTYPE_TO_GGML_TYPE:
                    raise ValueError(
                        f"Exporting {dtype.value} requires gguf-py from llama.cpp a946eb541a6d or newer. "
                        "Run `pip install ./gguf-py` in the llama.cpp checkout."
                    )
        info = builder.build_model_info(params_dict)
        if self._unaligned_modules:
            logger.warning(
                f"The GGUF file stores {len(self._unaligned_modules)} weights (e.g. {self._unaligned_modules[0]}) with "
                "their columns rearranged before encoding, which cuts GGUF blocks apart, but their fake quantization "
                "groups the columns in the original order: the evaluation of the quantized model in Quark differs from "
                "the GGUF file for these modules. Call `align_gguf_fake_quantization(model)` after quantizing, before "
                "evaluating. The exported file itself is not affected."
            )
        # The GGUF converter selects its writer from architectures. Configs created in memory or taken from a
        # multimodal model's text config may omit it; use the model class, as save_pretrained does.
        if not info["config"].get("architectures"):
            info["config"]["architectures"] = [type(self.model).__name__]

        # Save JSON info
        json_path = temp_quark_dir / f"{self.model_type}.json"
        with open(json_path, "w") as f:
            json.dump(info, f, indent=4)

        # Handle tensor sharing for safetensors
        data_ptr_list: list[str] = []
        for key, value in params_dict.items():
            if str(value.data_ptr()) in data_ptr_list:
                params_dict[key] = value.clone()
            else:
                data_ptr_list.append(str(value.data_ptr()))

        # Save safetensors
        if not is_safetensors_available():
            raise ImportError(
                "The function `export_gguf` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
            )

        safetensors_path = temp_quark_dir / f"{self.model_type}.safetensors"
        save_file(params_dict, safetensors_path)

        # Convert to GGUF format
        gguf_output_path = self.output_dir / f"{self.model_type}.gguf"
        convert_exported_model_to_gguf(
            model_name=self.model_type,
            json_path=json_path,
            safetensor_path=safetensors_path,
            tokenizer_dir=self.actual_tokenizer_path,
            output_file_path=gguf_output_path,
            pre_encoded_rules=pre_encoded_rules,
        )

        # Clean up temporary files
        shutil.rmtree(temp_quark_dir)

        logger.info(f"Successfully exported model to GGUF format: {gguf_output_path}")


def _reject_gguf_safetensors_export(model: nn.Module) -> None:
    """
    Refuse a safetensors export of a model quantized to a GGUF dtype. The importance matrix that weights the GGUF
    encoding is not part of the checkpoint, so a reloaded fake-quantized checkpoint could not encode IQ2_XXS / IQ2_XS
    weights and would encode IQ2_S weights unweighted, and the GGUF block formats are not idempotent, so already
    quantized weights would be quantized a second time.

    :param torch.nn.Module model: The quantized model to be exported.
    :raises NotImplementedError: If a quantizer of the model uses a GGUF dtype.
    """
    for module_name, module in model.named_modules():
        if isinstance(module, NonScaledFakeQuantize) and module.dtype in GGUF_DTYPES:
            raise NotImplementedError(
                f"`{module_name}` is quantized to {module.dtype.value}, which cannot be exported to safetensors: the "
                "checkpoint would lose the importance matrix and be quantized a second time when it is reloaded. "
                "Use export_gguf."
            )


def export_safetensors(
    model: torch.nn.Module,
    output_dir: str | Path,
    custom_mode: str = "quark",
    weight_format: str | None = None,
    pack_method: str = "reorder",
) -> None:
    """
    Export the quantized PyTorch model to Safetensors format.

    The model's network architecture or configuration is stored in the json file, and parameters including weight, bias, scale, and zero_point are stored in the safetensors file.

    :param torch.nn.Module model: The quantized model to be exported.
    :param Union[str, Path] output_dir: Directory to save the exported files.
    :param str custom_mode: Export mode determining quantization handling. Defaults to ``"quark"``. Possible values are:

        * ``"quark"``: standard quark format. This is the default and recommended format that should be favored.
        * ``"awq"``: targets AutoAWQ library.
        * ``"fp8"``: targets vLLM-compatible fp8 models.
    :param str weight_format: How to handle quantized parameters. One format applies to the entire export; ``"real_quantized"`` and ``"fake_quantized"`` are never mixed within a checkpoint. Leaving it unset selects ``"real_quantized"``, except for diffusers models, where the default is ``"fake_quantized"`` and packed output must be requested explicitly -- a packed diffusers checkpoint is only readable by a Quark that has the packed reload path. Possible values are:

        * ``"real_quantized"``: actual quantized parameters.
        * ``"fake_quantized"``: QDQ (Quantize-Dequantize) representation of quantized parameters.
    :param str pack_method: Real_quantized parameter packing strategy. Defaults to ``"reorder"``. Possible values are:

        * ``"reorder"``: reorder the real_quantized parameters layout for hardware.
        * ``"order"``: keep the original real_quantized parameters layout.
    :return: ``None``

    Example:

        .. code-block:: python

            from quark.torch import export_safetensors

            export_path = "./output_dir"
            export_safetensors(model, export_path, custom_mode="quark", weight_format="real_quantized", pack_method="reorder")
    """
    # Diffusers models use a dedicated exporter that calls ModelMixin.save_pretrained directly.
    is_diffusers_model = is_diffusers_available() and isinstance(model, ModelMixin)
    if weight_format is None:
        # Packed output is opt-in for diffusers: such a checkpoint is only readable by a
        # Quark that has the packed reload path, so the default stays fake_quantized.
        weight_format = "fake_quantized" if is_diffusers_model else "real_quantized"
    _reject_gguf_safetensors_export(model)

    if is_diffusers_model:
        exporter: BaseExporter = DiffusersSafetensorsExporter(
            model=model,
            output_dir=Path(output_dir),
            custom_mode=custom_mode,
            weight_format=weight_format,
            pack_method=pack_method,
        )
        exporter._export()
        return

    # Get quant_config from the model
    if getattr(model, "quark_quantized", False) and getattr(model, "quant_config", None) is None:
        raise ValueError("Model must have a 'quant_config' attribute if it is quantized with quark.")

    if custom_mode != "quark":
        logger.warning(
            f"The 'custom_mode' parameter is deprecated and will be removed in version 1.0. "
            f"Currently using custom_mode='{custom_mode}', but only 'quark' mode will be supported in the future. "
            f"Please migrate to using custom_mode='quark'."
        )

    # Choose the appropriate exporter based on custom_mode
    if custom_mode == "quark":
        exporter_cls = QuarkSafetensorsExporter
    elif custom_mode in ["awq", "fp8"]:
        exporter_cls = CustomSafetensorsExporter  # type: ignore
    else:
        raise ValueError(f"Custom_mode must be one of `quark`, `fp8`, `awq`, got {custom_mode}.")

    exporter = exporter_cls(
        model=model,
        output_dir=Path(output_dir),
        custom_mode=custom_mode,
        weight_format=weight_format,
        pack_method=pack_method,
    )
    exporter._export()


def export_onnx(
    model: torch.nn.Module,
    output_dir: str | Path,
    input_args: tuple[Any, ...],
    opset_version: int | None = None,
    input_names: list[str] = [],
    output_names: list[str] = [],
    verbose: bool = False,
    do_constant_folding: bool = True,
    operator_export_type: torch.onnx.OperatorExportTypes = torch.onnx.OperatorExportTypes.ONNX,
    uint4_int4_flag: bool = False,
    dynamo: bool = False,
) -> None:
    """
    Export the onnx graph of the quantized PyTorch model.

    :param torch.nn.Module model: The quantized model to be exported.
    :param Union[str, Path] output_dir: Directory to save the ONNX file
    :param Union[torch.Tensor, Tuple[float]] input_args: Example inputs for ONNX tracing.
    :param Optional[int] opset_version: The version of the ONNX opset to target. If not set, it will be valued the latest version that is stable for the current version of PyTorch. Defaults to ``None``.
    :param List[str] input_names: Names to assign to the input nodes of the onnx graph, in order. Defaults to ``[]``.
    :param List[str] output_names: Names to assign to the output nodes of the onnx graph, in order. Defaults to ``[]``.
    :param bool verbose: Flag to control showing verbose log or no. Defaults to ``False``.
    :param bool do_constant_folding: Flag to apply constant folding optimization. Defaults to ``True``.
    :param torch.onnx.OperatorExportTypes operator_export_type: Export operator type in onnx graph. The choices include ``OperatorExportTypes.ONNX``, ``OperatorExportTypes.ONNX_FALLTHROUGH``, ``OperatorExportTypes.ONNX_ATEN`` and ``OperatorExportTypes.ONNX_ATEN_FALLBACK``. Defaults to ``OperatorExportTypes.ONNX``.
    :param bool uint4_int4_flag: Flag to indicate uint4/int4 quantized model or not. Defaults to ``False``.
    :param bool dynamo: Whether to export the model with ``torch.export`` ExportedProgram instead of TorchScript. Please refer to `PyTorch documentation <https://docs.pytorch.org/docs/stable/onnx_dynamo.html#torch.onnx.export>`__ for more details. Defaults to ``False``.

    :return: None

    Example:

    .. code-block:: python

        from quark.torch import export_onnx

        export_onnx(model, output_dir, input_args)

    **Note**:
        Mix quantization of int4/uint4 and int8/uint8 is not supported currently.
        In other words, if the model contains both quantized nodes of uint4/int4 and uint8/int8, this function cannot be used to export the ONNX graph.
    """
    exporter = OnnxExporter(
        model=model,
        output_dir=Path(output_dir),
        input_args=input_args,
        opset_version=opset_version,
        input_names=input_names,
        output_names=output_names,
        verbose=verbose,
        do_constant_folding=do_constant_folding,
        operator_export_type=operator_export_type,
        uint4_int4_flag=uint4_int4_flag,
        dynamo=dynamo,
    )
    exporter._export()


def export_gguf(
    model: torch.nn.Module,
    output_dir: str | Path,
    model_type: str,
    tokenizer_path: str | Path,
    architecture_config: str | Path | None = None,
) -> None:
    """
    Export the gguf file of the quantized PyTorch model.

    :param torch.nn.Module model: The quantized model to be exported.
    :param Union[str, Path] output_dir: Directory to save the GGUF file
    :param str model_type: The model type of the model, e.g. ``"gpt2"``, ``"gptj"``, or ``"llama"``.
    :param Union[str, Path] tokenizer_path: Tokenizer needs to be encoded into gguf model. This argument specifies the directory path of the tokenizer, which contains tokenizer.json, tokenizer_config.json and/or tokenizer.model.
    :param Optional[Union[str, Path]] architecture_config: A JSON file, or a directory of JSON files, describing how to write the models of an architecture that has no writer in Quark (the metadata keys, the vocabulary and the tensors to rearrange, see ``quark.torch.export.gguf_export.architecture_config``). Default is ``None``. A config whose rules write tensors that only a recent ``gguf`` knows (``attn_qkv_gate`` and ``ssm_beta_alpha`` of the ``qwen35``, ``qwen35moe`` and ``qwen4exp`` configs) needs the ``gguf-py`` of llama.cpp a946eb541a6d or newer (``pip install ./gguf-py`` in a llama.cpp checkout; ``gguf`` 0.19.0 from PyPI is too old). Otherwise the export stops with an error that names the missing tensors before any weight is encoded. Some rules of a config rearrange a weight before it is encoded because they cut GGUF blocks apart (the value-head column reorder of the Qwen3.5 ``linear_attn.out_proj`` with ``Q4_K``, ``IQ4_XS`` and the ``IQ2`` formats), as llama.cpp does; the file is then correct, but the fake quantization of Quark, which groups the columns in Hugging Face order, differs from it. Call :py:func:`align_gguf_fake_quantization` after quantizing to evaluate what the file holds; the export warns about the modules it would apply to.

    :return: None

    Example:

    .. code-block:: python

        from quark.torch import export_gguf
        export_gguf(model, output_dir, model_type, tokenizer_path)

    Note:
        Supported weight-only formats are asymmetric int4 per_group quantization with ``group_size=32`` (``Q4_1``) and
        the ``gguf_*`` block formats. Supported models include Llama2-7b, Llama2-13b, Llama2-70b, and Llama3-8b.
    """
    if not is_gguf_available_and_minimum_version():
        raise ImportError(
            "The function `export_gguf` requires the package `gguf>=0.10.0` to be installed, but it was not found. Please install `gguf>=0.10.0`."
        )

    exporter = GgufExporter(
        model=model,
        output_dir=Path(output_dir),
        model_type=model_type,
        tokenizer_path=tokenizer_path,
        architecture_config=architecture_config,
    )
    exporter._export()


class BaseImporter(ABC):
    """Base class for all model importers."""

    @abstractmethod
    def _validate(self) -> None:
        """Validate import parameters and model compatibility."""
        pass

    @abstractmethod
    def _import_impl(self) -> torch.nn.Module:
        """Perform the actual import operation."""
        pass

    def _import(self, *args: Any, **kwargs: Any) -> torch.nn.Module:
        """Process the model for validation and import. Sets attributes, validates, and imports."""
        for k, v in kwargs.items():
            setattr(self, k, v)
        self._validate()
        return self._import_impl()


class SafetensorsImporter(BaseImporter):
    """Importer for Safetensors format."""

    def __init__(self) -> None:
        super().__init__()
        # Declare attributes that will be set by _import method
        self.model: torch.nn.Module
        self.model_dir: str
        self.multi_device: bool

    def _validate(self) -> None:
        """Validate Safetensors import parameters."""
        if not is_safetensors_available():
            raise ImportError(
                "The function `import_model_from_safetensors` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
            )

    def _import_impl(self) -> torch.nn.Module:
        """Import model from Safetensors format."""
        logger.info("Start importing safetensors quantized model ...")

        # Create temporary model config object
        model_config = PretrainedConfig(pretrained_dir=self.model_dir)

        # Load weights from file, on cpu device.
        checkpoint_weights = _load_weights_from_safetensors(self.model_dir)

        # A checkpoint exported with the original checkpoint names is mapped back to the module names.
        names = {
            name
            for name, _ in chain(
                self.model.named_modules(),
                self.model.named_parameters(remove_duplicate=False),
                self.model.named_buffers(remove_duplicate=False),
            )
            if name
        }
        conversions = _import_conversions(self.model)
        converted_weights = _checkpoint_names_to_module_names(checkpoint_weights, conversions, names)
        _use_module_layer_names(model_config.quantization_config, conversions, names)
        names_restored = converted_weights.keys() != checkpoint_weights.keys()
        checkpoint_weights = converted_weights

        # For some transformer models, the huggingface checkpoint keys are different from the model.state_dict keys.
        # So we need to convert the checkpoint keys to model.state_dict keys using the _checkpoint_conversion_mapping attribute.
        if (
            not names_restored
            and hasattr(self.model, "_checkpoint_conversion_mapping")
            and len(self.model._checkpoint_conversion_mapping) > 0
        ):
            checkpoint_conversion_mapping = self.model._checkpoint_conversion_mapping
            converted_weights = {}
            for name, param in checkpoint_weights.items():
                new_name = name
                for pattern, replacement in checkpoint_conversion_mapping.items():
                    converted_name = re.sub(pattern, replacement, name)
                    if converted_name != name:
                        new_name = converted_name
                        break  # Apply first matching pattern only
                converted_weights[new_name] = param
            checkpoint_weights = converted_weights

        original_model_on_meta_device = False
        for name, param in chain(self.model.named_parameters(), self.model.named_buffers()):
            if param.device.type == "meta":
                original_model_on_meta_device = True
                break

        if original_model_on_meta_device:
            has_non_persistent_buffers = any(
                len(submodule._non_persistent_buffers_set) > 0 for submodule in self.model.modules()
            )

            if has_non_persistent_buffers:
                if not self.multi_device:
                    for name, module in self.model.named_modules():
                        for buffer_name in module._non_persistent_buffers_set:
                            # NOTE: How could a buffer be None here? Does this case really exist anywhere?
                            buffer = getattr(module, buffer_name, None)
                            if buffer is not None and buffer.device.type == "meta":
                                raise ValueError(
                                    "Importing a model containing non-persistent buffers on meta device is not supported. Consider initializing the model with `no_init_weights()` and `init_empty_weights()` context to initialize non-persistent buffers only."
                                )

                # Initialize non-persistent buffers from meta device (only when multi_device=True)
                for name, module in self.model.named_modules():
                    if len(module._non_persistent_buffers_set) > 0:
                        target_device = (
                            module._hf_hook.execution_device
                            if hasattr(module, "_hf_hook")
                            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                        )
                        for buffer_name in module._non_persistent_buffers_set:
                            buffer = getattr(module, buffer_name, None)
                            if buffer is not None and buffer.device.type == "meta":
                                setattr(
                                    module,
                                    buffer_name,
                                    torch.zeros(
                                        buffer.shape,
                                        dtype=buffer.dtype,
                                        device=target_device,
                                    ),
                                )

        # Build model with quantization support
        model = _build_quantized_model(self.model, model_config, checkpoint_weights)

        # Shared-rotation native import: if the checkpoint stores one rotation per
        # unique in_features (`shared_input_rotation_<size>`) rather than a per-layer
        # `input_rotation`, expand it into each online-rotation layer's buffer so the
        # standard per-layer load path fills them. Keeps the on-disk export compact
        # (one matrix per size) while reusing the normal rotation runtime.
        shared_rot = {
            k: v for k, v in checkpoint_weights.items() if k.split(".")[-1].startswith("shared_input_rotation_")
        }
        if shared_rot:
            size_to_rot = {int(k.split("shared_input_rotation_")[-1]): v for k, v in shared_rot.items()}
            for name, submodule in model.named_modules():
                if isinstance(submodule, QParamsLinearWithRotation):
                    size = submodule.rotation_size
                    rot_key = f"{name}.input_rotation"
                    if rot_key not in checkpoint_weights and size in size_to_rot:
                        # No copy: every layer of a given size references the same
                        # matrix, so the checkpoint stays as compact in memory as it is
                        # on disk (one matrix per size, not per layer). Nothing mutates
                        # it in place, and `.to(device)` below re-copies only when layers
                        # land on different devices.
                        checkpoint_weights[rot_key] = size_to_rot[size]
            for k in shared_rot:
                del checkpoint_weights[k]

        # Save cache-related keys BEFORE any filtering or state_dict operations
        # (needed for real_quantized mode where these keys are not in model's state_dict)
        cache_state_dict = {
            k: v for k, v in checkpoint_weights.items() if ".output_scale" in k and ("k_proj" in k or "v_proj" in k)
        }

        # e.g. fix .qweight -> .weight_quantizer.weight
        # .weight_scale -> .weight_quantizer.scale
        checkpoint_weights = _fix_loaded_weights_key_mismatch(
            checkpoint_weights,
            weight_format=model_config.weight_format,
            custom_mode=model_config.quantization_config["quant_method"],
        )

        # Handle parameter untying
        if is_accelerate_available():
            _untie_parameters(model, checkpoint_weights)

        if cache_state_dict:
            logger.debug(
                f"Saved {len(cache_state_dict)} cache keys before filtering. Cache keys: {', '.join(list(cache_state_dict.keys()))}."
            )

        # Get current model state dict
        model_state_dict = model.state_dict()

        # In case we are loading the quantized weights into a model that is not on meta device,
        # we re-use the original device the weights were placed on, as `assign=True` is used later.
        # This is helpful e.g. in case the original model was dispatched to multiple
        # devices ahead of time with `accelerate`.
        missing_keys = []
        for name, param in model_state_dict.items():
            if name not in checkpoint_weights:
                missing_keys.append(name)
            else:
                if param.device.type != "meta":
                    checkpoint_weights[name] = checkpoint_weights[name].to(param.device)

        # NOTE: We may be loading a checkpoint with untied weights (e.g. embed_tokens.weight and lm_head.weight are not duplicated in the checkpoint). In this case, and only in this case, we authorize missing keys, handled later by `model.tie_weights()`.
        if hasattr(model, "tie_weights"):
            tied_weights_keys = _get_tied_weight_keys(model)
            if len(set(missing_keys) - set(tied_weights_keys)) > 0:
                raise ValueError(
                    f"The loaded checkpoint misses the keys {missing_keys} present in the model weights (which is larger than the tied weights {tied_weights_keys}). Some weights are not initialized. Please open an issue or double check your model."
                )
        elif len(missing_keys) > 0:
            raise ValueError(
                f"The loaded checkpoint misses the weight keys {missing_keys} present in the model weights. Some weights are not initialized. Please open an issue or double check your model."
            )

        # Handle multi-device loading if enabled
        if self.multi_device and is_accelerate_available():
            _handle_multi_device_loading(model, checkpoint_weights)

        # Load weights into model with strict=False to handle missing quantization parameters
        model.load_state_dict(checkpoint_weights, assign=True, strict=False)

        if hasattr(model, "tie_weights"):
            # Main goal here is to call `model.tie_weights()`, as tied weights may have not been loaded.
            # NOTE: Quark somewhat "supports" quantizing `lm_head` nn.Linear. However, there is no proper handling of tied weights in this case (embed_tokens still serialized in bf16/fp16 - thus in practice untied).
            # Essentially, we do not want `tie_weights()` to replace quantized weights (e.g. lm_head), that were previously loaded in `model.load_state_dict`, by their non-quantized counterpart (e.g. embed_tokens).
            tied_weights_keys = _get_tied_weight_keys(model)
            data_ptrs = {name: getattr_recursive(model, name).data_ptr() for name in tied_weights_keys}

            model.tie_weights()

            modified_parameters_names = [
                name for name in tied_weights_keys if getattr_recursive(model, name).data_ptr() != data_ptrs[name]
            ]

            if len(set(missing_keys) - set(modified_parameters_names)) > 0:
                raise ValueError(
                    f"The loaded checkpoint misses the weight keys {missing_keys} present in the model weights, and weight tying did not initialize them properly (`model.tie_weights()` tied only {modified_parameters_names}. Please open an issue."
                )

            checkpoint_weights = {
                key: checkpoint_weights[key] for key in modified_parameters_names if key in checkpoint_weights
            }

            for name in checkpoint_weights:
                # We do not use `load_state_dict` here as we may have a size mismatch after tying weights.
                setattr_recursive(model, name, torch.nn.Parameter(checkpoint_weights[name], requires_grad=False))

        # Convert model
        model = _convert_quantized_model(model, model_config)

        config_from_model = getattr(model, "quant_config", None)
        if config_from_model is not None:
            # Use the saved cache state dict for import
            import_model_with_cache_from_safetensors(model, cache_state_dict, config_from_model)

        logger.info("safetensors quantized model imported successfully.")
        return model


def import_model_from_safetensors(
    model: torch.nn.Module | None,
    model_dir: str,
    multi_device: bool = False,
    trust_remote_code: bool = False,
    attn_implementation: str = "eager",
    device: str = "cuda",
    multi_gpu: str | bool | None = False,
) -> torch.nn.Module:
    """
    Imports a quantized model from the local directory ``model_dir``.

    When ``model`` (a non-quantized ``nn.Module``) is provided, quantized weights are loaded into it and returned as-is.

    The option ``model=None`` is only supported for Transformers (https://github.com/huggingface/transformers) models, not arbitrary ``nn.Module``. In this case, a model skeleton is automatically created from the config
    in ``model_dir`` on meta device (zero memory), quantized weights are loaded, and the
    model is dispatched to the target device(s) before returning.

    :param model: The model to load weights into, or ``None`` to create a skeleton automatically.
    :param str model_dir: Directory containing the model files (``config.json`` and ``model.safetensors``)
    :param bool multi_device: Whether to use multi-device loading using Accelerate library. Defaults to ``False``.
    :param bool trust_remote_code: Whether to trust remote code for custom models. Only used when ``model`` is ``None``. Defaults to ``False``.
    :param str attn_implementation: Attention implementation to use. Only used when ``model`` is ``None``. Defaults to ``"eager"``.
    :param str device: Target device when not using multi-GPU. Only used when ``model`` is ``None``. Defaults to ``"cuda"``.
    :param multi_gpu: Multi-GPU strategy. Only used when ``model`` is ``None``. Defaults to ``False``.

    :return: The model with loaded weights and proper quantization modules.
    """
    importer = SafetensorsImporter()

    # model is not None → load weights into existing model, return as-is.
    if model is not None:
        return importer._import(model=model, model_dir=model_dir, multi_device=multi_device)

    from quark.torch.utils.llm.model_preparation import create_model_skeleton, get_device_max_memory

    # model is None → create skeleton, load weights, then dispatch to device below.
    model = create_model_skeleton(
        model_dir=model_dir,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
    )
    model = importer._import(model=model, model_dir=model_dir, multi_device=multi_device)

    if multi_gpu or multi_device:  # pragma: no cover
        max_memory = get_device_max_memory() if multi_device else None
        device_map = create_auto_adjusted_device_map(model.config, max_memory=max_memory)
        if isinstance(device_map, str):
            logger.warning(
                "create_auto_adjusted_device_map returned '%s', falling back to infer_auto_device_map", device_map
            )
            device_map = infer_auto_device_map(model, max_memory=max_memory)
        model = dispatch_model(model, device_map)
    else:
        model = model.to(device)

    model.eval()
    return model


def save_params(
    model: nn.Module,
    model_type: str,
    args: tuple[Any, ...] | None = None,
    kwargs: dict[str, Any] | None = None,
    export_dir: Path | str = tempfile.gettempdir(),  # noqa: B008
    quant_mode: QuantizationMode = QuantizationMode.eager_mode,
    compressed: bool = False,
    reorder: bool = True,
) -> None:
    """
    Save the network architecture or configurations and parameters of the quantized model.
    For eager mode quantization, the model's configurations are stored in json file, and parameters including weight, bias, scale, and zero_point are stored in safetensors file.
    For fx_graph mode quantization, the model's network architecture and parameters are stored in pth file.

    :param torch.nn.Module model: The quantized model to be saved.
    :param str model_type: The type of the model, e.g. gpt2, gptj, llama or gptnext.
    :param Optional[Tuple[Any, ...]] args: Example tuple inputs for this quantized model. Only available for fx_graph mode quantization. Default is ``None``.
    :param Optional[Dict[str, Any]] kwargs: Example dict inputs for this quantized model. Only available for fx_graph mode quantization. Default is ``None``.
    :param Union[Path, str] export_dir: The target export directory.
    :param QuantizationMode quant_mode: The quantization mode. The choice includes ``QuantizationMode.eager_mode`` and ``QuantizationMode.fx_graph_mode``. Default is ``QuantizationMode.eager_mode``.
    :param bool compressed: Export the compressed (real quantized) model or QDQ model, Default is ``False`` and it exports the QDQ model.
    :param bool reorder: pack method, uses pack the weight (eg. packs four ``torch.int8`` value into one ``torch.int32`` value). Default is ``True``.

    :return: None

    Examples:

    .. code-block:: python

        # eager mode:
        from quark.torch import save_params
        save_params(model, model_type=model_type, export_dir="./save_dir")

    .. code-block:: python

        # fx_graph mode:
        from quark.torch.export.api import save_params
        save_params(model,
                    model_type=model_type,
                    args=example_inputs,
                    export_dir="./save_dir",
                    quant_mode=QuantizationMode.fx_graph_mode)
    """
    logger.info("Start saving parameters of quantized model ...")

    for name, submodule in model.named_modules():
        if isinstance(submodule, ScaledFakeQuantize | NonScaledFakeQuantize):
            if not submodule.frozen_params and not submodule.is_dynamic:
                raise ValueError(
                    f"`model = ModelQuantizer.freeze(model)` needs to be called prior to running `save_params`, but found soft parameters in the model (in {name}). Please double check your code or open an issue."
                )

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    if quant_mode is QuantizationMode.eager_mode:
        if not is_safetensors_available():
            raise ImportError(
                "The function `save_params` with `quant_mode=QuantizationMode.eager_mode` requires the package `safetensors` to be installed, but it was not found. Please install `safetensors`."
            )
        params_dict: dict[str, torch.Tensor] = {}
        builder = NativeModelInfoBuilder(model=model, config=JsonExporterConfig())
        info = builder.build_model_info(params_dict, compressed=compressed, reorder=reorder)
        json_path = export_dir / f"{model_type}.json"
        with open(json_path, "w") as f:
            json.dump(info, f, indent=4)

        # handle tensors shared
        data_ptr_list: list[str] = []
        for key, value in params_dict.items():
            if str(value.data_ptr()) in data_ptr_list:
                params_dict[key] = value.clone()
            else:
                data_ptr_list.append(str(value.data_ptr()))

        params_path = export_dir / f"{model_type}.safetensors"
        save_file(params_dict, params_path)
    elif quant_mode is QuantizationMode.fx_graph_mode:
        if args is None:
            raise ValueError("args should not be None when saving fx_graph_mode quantized model")
        model_file_path = export_dir / f"{model_type}_quantized.pth"
        exported_model = torch.export.export(model, args, kwargs=kwargs)
        torch.export.save(exported_model, model_file_path)

    logger.info(f"Parameters of quantized model saved to {export_dir} successfully.")


def _map_to_quark(model: nn.Module, quantization_config: QConfig, pack_method: str, custom_mode: str) -> None:
    """
    Maps a non-quantized model (possibly on meta device) to a model with QParamsLinear layers with weights not initialized. This function is useful to later load a checkpoint in the quark model using `model.load_state_dict(state_dict)`.

    Parameters:
        model (torch.nn.Module): An instance of the original not-quantized model. This model may be on `meta` device, or may have random weights.
        quantization_config (QConfig): The quantization configuration orginally used to quantize the model in Quark.
        pack_method (str): The packing method used when the model was serialized.
        custom_mode (str): The custom mode to use to initialize the `QParamsLinear` layers. The recommended mode is simply quark-native `"quark"`, but `"awq"` and `"fp8"` are also available.
    """
    named_modules = dict(model.named_modules(remove_duplicate=False))

    layers_online_rotation = []
    rotation_config = quantization_config.get_rotation_config()
    if rotation_config is not None:
        # Generic targeting: if an explicit `online_rotation_layers` list is provided
        # on the online config, use it directly instead of deriving targets from the
        # per-architecture `scaling_layers` template. This lets a hand-crafted native
        # export (any model) declare its rotated layers without a model-type template.
        # Backward-compatible: only taken when the explicit list is set.
        explicit_online_layers = None
        if rotation_config.online_config is not None:
            explicit_online_layers = getattr(rotation_config.online_config, "online_rotation_layers", None)
        if explicit_online_layers:
            layers_online_rotation = list(explicit_online_layers)
        else:
            layers_online_rotation = RotationProcessor.get_online_rotation_layers(rotation_config, model)

        if rotation_config.r3:
            raise NotImplementedError(
                "Reloading a model quantization using rotation algorithm with r3=True is not supported at the moment. Please open an issue."
            )

    for op_name, float_module in tqdm(named_modules.items()):
        # Check if this is a pre-quantized linear (e.g. FP8Linear, compressed linear layer from compressed-tensors library).
        is_prequant = is_prequantized_linear(float_module)

        # For pre-quantized linears, use nn.Linear type to get config; otherwise use actual type
        config_type = nn.Linear if is_prequant else type(float_module)
        layer_quantization_config = get_layer_quant_config(quantization_config, config_type, op_name)

        # Handle both nn.Linear and pre-quantized linears in quantization list
        if layer_quantization_config is not None and (isinstance(float_module, nn.Linear) or is_prequant):
            if op_name in layers_online_rotation:
                qparams_linear_cls = QParamsLinearWithRotation
            else:
                qparams_linear_cls = QParamsLinear

            qparams_linear = qparams_linear_cls.from_module(
                linear=float_module,
                custom_mode=custom_mode,
                pack_method=pack_method,
                algo_config=quantization_config.algo_config,
                quant_config=layer_quantization_config,
            )

            # for multi_device, hook can offer info.
            if hasattr(float_module, "_hf_hook"):
                hook = float_module._hf_hook
                quark_hook = clone_align_devices_hook(hook)
                add_hook_to_module(qparams_linear, quark_hook)
            setattr_recursive(model, op_name, qparams_linear)
            float_module.to("meta")
            del float_module
            # You have to add this func to lower the peak memory.
            torch.cuda.empty_cache()


def _move_quantizer_to_dict(model: nn.Module) -> None:
    """
    Move the model's QParamsLinear quantizer to a dict which will work will tp

    Parameters:
        model (torch.nn.Module): An instance of the original not-quantized model. This model may be on `meta` device, or may have random weights.
    """
    dict_name = "_quant_dict"
    quantizer_names = ["weight_quantizer", "input_quantizer", "output_quantizer", "bias_quantizer"]
    named_modules = dict(model.named_modules(remove_duplicate=False))

    for module_name, float_module in tqdm(named_modules.items()):
        # If the current object have the quantizer specified as input names, update it to Nine and save to the dict.
        if isinstance(float_module, torch.nn.Linear | torch.nn.Module):  # pragma: no cover
            if hasattr(float_module, dict_name):
                qdict = {}
                for quantizer_name in quantizer_names:
                    if hasattr(float_module, quantizer_name):
                        quantizer = getattr(float_module, quantizer_name, None)
                        if quantizer is not None:
                            qdict[quantizer_name] = quantizer
                            setattr(float_module, quantizer_name, None)

                if len(qdict) > 0:
                    setattr(float_module, dict_name, qdict)
