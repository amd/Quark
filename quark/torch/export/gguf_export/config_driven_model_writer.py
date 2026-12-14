#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version, is_safetensors_available
from quark.common.utils.log import ScreenLogger
from quark.torch.export.gguf_export.architecture_config import (
    ArchitectureConfig,
    HyperparameterRule,
    MissingValueError,
    TensorRule,
    evaluate_expression,
    load_architecture_configs,
)
from quark.torch.export.gguf_export.gguf_model_writer import ModelWriter, QuantizedTensorModelWriter

if is_gguf_available_and_minimum_version():
    import gguf  # type: ignore
if is_safetensors_available():
    from safetensors import safe_open

logger = ScreenLogger(__name__)

#: The architecture configurations that are registered, by the name of the Hugging Face architecture.
ARCHITECTURE_CONFIGS: dict[str, ArchitectureConfig] = {}

_MISSING = object()

# The tensors of the vision tower of a multimodal model (`model.visual.*` of Qwen3.5 / Qwen3.8), which
# `convert_hf_to_gguf.py` does not write into the file of the language model (they go to a separate projector file).
_VISION_PREFIX = "visual."

#: Replaces what a tensor rule fills in a name (``\g<bid>``, ``{num_hidden_layers}``) by block 0, whose names every
#: architecture has.
_NAME_PLACEHOLDER = re.compile(r"\\g<[^>]+>|\{[^{}]+\}")


def missing_gguf_tensor_names(config: ArchitectureConfig) -> list[str]:
    """
    The tensors that the rules of ``config`` write under a GGUF name of their own (``blk.0.attn_qkv_gate``, ...), which
    the installed ``gguf`` package does not know for the architecture of ``config``.

    ``gguf.TensorNameMap`` maps Hugging Face names only, so the tensors that a rule builds by joining or cutting others
    (``[attn_qkv | attn_gate]`` of Qwen3.5) are named directly, and the writer accepts such a name only if the tensor
    table of the architecture has it. The ``gguf`` of PyPI (0.19.0) knows the ``QWEN35`` architecture but neither
    ``attn_qkv_gate`` nor ``ssm_beta_alpha``, so without this check the export fails after the weights are encoded.

    :param ArchitectureConfig config: The architecture configuration.
    :return: The names (of block 0, without ``.weight``), empty if the installed ``gguf`` knows all of them.
    """
    architecture = gguf.MODEL_ARCH[config.gguf_architecture]
    known: set[str] = set()
    for tensor in gguf.MODEL_TENSORS.get(architecture, ()):
        known.add(gguf.TENSOR_NAMES[tensor].format(bid=0))
    missing: list[str] = []
    for rule in config.tensor_rules:
        for template in (rule.replacement, *rule.outputs):
            name = _NAME_PLACEHOLDER.sub("0", template)
            stem, _, suffix = name.rpartition(".")
            if name.startswith("blk.") and suffix in ("weight", "bias") and stem not in known and stem not in missing:
                missing.append(stem)
    return missing


def check_gguf_supports_architecture_config(config: ArchitectureConfig) -> None:
    """
    Raise a clear error, before anything is encoded, if the installed ``gguf`` does not know a tensor that the rules of
    ``config`` write (see :py:func:`missing_gguf_tensor_names`).

    :param ArchitectureConfig config: The architecture configuration.
    :raises ValueError: If a tensor is unknown, naming the tensors and the ``gguf-py`` that has them.
    """
    missing = missing_gguf_tensor_names(config)
    if missing:
        raise ValueError(
            f"The installed `gguf` package does not know the tensors {missing} of the architecture "
            f"{config.gguf_architecture}, which the architecture config writes. Install the `gguf-py` of llama.cpp "
            "a946eb541a6d or newer (`pip install ./gguf-py` in a llama.cpp checkout); the release on PyPI (0.19.0) is "
            "older."
        )


class ConfigDrivenModelWriter(QuantizedTensorModelWriter):
    """
    A writer whose architecture-specific parts, the metadata keys, the vocabulary and the tensors to rearrange or
    to skip, come from an :py:class:`ArchitectureConfig` instead of from code. The tensors are named by
    ``gguf.TensorNameMap`` of the architecture and quantized weights are written by the shared tensor loop, so every
    quantization format works with every configured architecture.
    """

    # Rule indices per weight name that the exporter applied before encoding (see pre_encoding_rules).
    pre_encoded_rules: dict[str, tuple[int, ...]] = {}
    # The GGUF format of the tensor being transformed, set by write_tensors (None: not stored as blocks, or unknown).
    _current_raw_dtype: Any = None
    # Whether the export is quantized (some weight has a quantization), set by write_tensors before the first tensor: the
    # `force_float16` rule only applies then.
    _quantized_export: bool = False
    # Whether the checkpoint lacks the tensors of the extra block (the MTP layer), see _has_tensors_with_prefix.
    _extra_block_absent: bool = False

    def __init__(
        self,
        model_name: str,
        json_path: Path,
        safetensor_path: Path,
        tokenizer_dir: Path,
        fname_out: Path,
        is_big_endian: bool = False,
        use_temp_file: bool = False,
    ):
        with open(json_path) as json_file:
            exported_config = json.load(json_file)["config"]
        self.architecture_config = ARCHITECTURE_CONFIGS[exported_config["architectures"][0]]
        # Checked before the metadata or any tensor is written (see missing_gguf_tensor_names).
        check_gguf_supports_architecture_config(self.architecture_config)
        extra_block_prefix = self.architecture_config.extra_block_prefix
        # Set before the base class writes the metadata, which skips the MTP entries then.
        self._extra_block_absent = extra_block_prefix is not None and not self._has_tensors_with_prefix(
            safetensor_path, extra_block_prefix
        )
        self._held_experts: dict[tuple[Any, ...], dict[int, Any]] = {}
        super().__init__(
            model_name=model_name,
            json_path=json_path,
            safetensor_path=safetensor_path,
            tokenizer_dir=tokenizer_dir,
            fname_out=fname_out,
            is_big_endian=is_big_endian,
            use_temp_file=use_temp_file,
        )
        self._add_extra_blocks()

    @staticmethod
    def _has_tensors_with_prefix(safetensor_path: Path, prefix: str) -> bool:
        """
        Whether the checkpoint has tensors of the MTP layer. ``transformers`` does not load that layer, so a quantized
        model exported from memory has none: the file must not announce an extra block (its
        ``block_count``, ``nextn_predict_layers`` and per-layer arrays) that has no tensors, llama.cpp would not find it.
        """
        # Only the names are read (the header of the file), so no device is involved.
        with safe_open(safetensor_path, framework="pt") as checkpoint:
            return any(name.startswith(prefix) or f".{prefix}" in name for name in checkpoint.keys())  # noqa: SIM118

    def _add_extra_blocks(self) -> None:
        self._extra_block_count = 0
        if self._extra_block_absent:
            return  # The checkpoint has no MTP layer: no extra block, so block_count and the per-layer arrays omit it.
        if self.architecture_config.extra_blocks is not None:
            self._extra_block_count = int(
                evaluate_expression(self.architecture_config.extra_blocks, self._lookup_or_raise)
            )
            self.block_count += self._extra_block_count

    @property
    def model_arch(self) -> gguf.MODEL_ARCH:
        return gguf.MODEL_ARCH[self.architecture_config.gguf_architecture]

    def _lookup(self, dotted_path: str) -> Any:
        """Read an entry of the Hugging Face configuration, ``"a.b"`` being the entry ``b`` of the entry ``a``."""
        value: Any = self.hparams
        for part in dotted_path.split("."):
            if not isinstance(value, dict) or part not in value:
                return _MISSING
            value = value[part]
        return value

    def _lookup_or_raise(self, dotted_path: str) -> Any:
        value = self._lookup(dotted_path)
        if value is _MISSING or value is None:
            raise MissingValueError(dotted_path)
        return value

    def _checkpoint_tensor_name(self, suffix: str) -> str:
        """The name of the tensor of the checkpoint that ends with ``suffix``, like convert_hf_to_gguf.py finds it."""
        # Only the names are read (the header of the file), so no device is involved.
        with safe_open(self.safetensor_path, framework="pt") as checkpoint:
            for name in checkpoint.keys():  # noqa: SIM118 (a safetensors file is not a dict)
                if name.endswith(suffix):
                    return str(name)
        raise MissingValueError(suffix)

    def _tensor_values(self, suffix: str) -> list[Any]:
        """
        The values of a tensor of the checkpoint, for metadata that convert_hf_to_gguf.py reads from tensor values
        instead of the configuration, e.g. the int64 hash constants ``ple.layer_multipliers``, ``ple.head_offsets`` and
        ``ple.head_vocab_sizes`` of Qwen3.8-Flash-Next (``_read_hash_constants`` of conversion/qwen4exp.py). The tensor is
        read as stored, so int64 values are exact (they are up to 45 bits and would be rounded as float32).
        """
        name = self._checkpoint_tensor_name(suffix)
        # The values become metadata through Python lists, so they are read on the host like every tensor the writer writes.
        with safe_open(self.safetensor_path, framework="pt", device="cpu") as checkpoint:
            values: list[Any] = checkpoint.get_tensor(name).flatten().tolist()
        return values

    def _tensor_shape(self, suffix: str) -> list[int]:
        """
        The shape of a tensor of the checkpoint, without reading its data, for metadata that convert_hf_to_gguf.py takes
        from a tensor shape, e.g. ``embedding_length_per_layer_input`` of Qwen3.8-Flash-Next is the row length of its
        n-gram embedding shards (``_place_ple_shard`` of conversion/qwen4exp.py).
        """
        name = self._checkpoint_tensor_name(suffix)
        # Only the shape is read (the header of the file), so no device is involved.
        with safe_open(self.safetensor_path, framework="pt") as checkpoint:
            shape = list(checkpoint.get_slice(name).get_shape())
        # A quantized export stores GGUF blocks as uint8 rows of `row_bytes` bytes, not as the logical row of the
        # model. Without converting back, the metadata of a quantized n-gram embedding (IQ4_NL: 160 -> 90) is wrong.
        quant_info = self.parse_quant_info()
        if name in quant_info and self.is_gguf_block_quant(quant_info[name]):
            block_size, type_size = gguf.GGML_QUANT_SIZES[self.get_quant_type_from_weight_quant(quant_info[name])]
            shape[-1] = shape[-1] // type_size * block_size
        return shape

    def _evaluate(self, expression: str) -> Any:
        """Evaluate an expression of a hyperparameter, which may also read tensors of the checkpoint."""
        functions = {"tensor_values": self._tensor_values, "tensor_shape": self._tensor_shape}
        return evaluate_expression(expression, self._lookup_or_raise, functions)

    def _resolve_per_layer(self, rule: HyperparameterRule) -> list[Any]:
        assert rule.per_layer is not None
        layer_types = self._lookup_or_raise(rule.per_layer["source"])
        extra_blocks = getattr(self, "_extra_block_count", 0)
        values = rule.per_layer["values"]

        def element_of(element: Any) -> Any:
            return evaluate_expression(element, self._lookup_or_raise) if isinstance(element, str) else element

        elements = []
        for layer_type in layer_types[: self.block_count - extra_blocks]:
            label = layer_type if layer_type in values else str(layer_type)
            if label not in values:
                raise ValueError(f"`per_layer.values` of `{rule.key}` has no entry for the layer type {layer_type!r}.")
            elements.append(element_of(values[label]))
        if "extra" in rule.per_layer:
            elements.extend(element_of(rule.per_layer["extra"]) for _ in range(extra_blocks))
        return elements

    def _resolve_hyperparameter(self, rule: HyperparameterRule) -> Any:
        if rule.per_layer is not None:
            try:
                return self._resolve_per_layer(rule)
            except MissingValueError:
                return None
        if rule.expression is not None:
            try:
                return self._evaluate(rule.expression)
            except MissingValueError:
                return None
        if rule.source_keys:
            for source_key in rule.source_keys:
                value = self._lookup(source_key)
                if value is not _MISSING and value is not None:
                    return value
        return None

    def set_gguf_parameters(self) -> None:
        super().set_gguf_parameters()
        self._write_nested_config_parameters()
        self._write_hyperparameters()

    def _write_nested_config_parameters(self) -> None:
        """
        The metadata that ``TextModel.set_gguf_parameters`` of ``convert_hf_to_gguf.py`` writes for every
        architecture, and that the base class of this writer cannot read from the nested configuration of a multimodal
        model: the number of experts (``num_local_experts``, ``num_experts`` or ``n_routed_experts``) and the head
        dimension, which is the key and value length of attention.
        """
        if (number_of_experts := self.hparams.get("num_experts")) is not None:
            self.gguf_writer.add_expert_count(number_of_experts)  # type: ignore[arg-type]
            logger.info(f"gguf: expert count = {number_of_experts}")
        if (head_dim := self.hparams.get("head_dim")) is not None:
            self.gguf_writer.add_key_length(head_dim)  # type: ignore[arg-type]
            self.gguf_writer.add_value_length(head_dim)  # type: ignore[arg-type]

    def load_hparams(self) -> dict[str, int | str | Any]:
        # The language model of a multimodal model is in a nested configuration, whose entries count as top-level ones.
        hparams = dict(super().load_hparams())
        if "text_config" in hparams:
            hparams = {**hparams, **hparams["text_config"]}  # type: ignore[dict-item]
        # transformers may load only the language model of a multimodal checkpoint, whose configuration lacks entries
        # of the full one that convert_hf_to_gguf.py reads from config.json (e.g. `image_token_id` of
        # Qwen3.8-Flash-Next): only the entries the model configuration lacks are taken from the checkpoint directory.
        checkpoint_config_path = Path(getattr(self, "tokenizer_dir", "") or "") / "config.json"
        if checkpoint_config_path.is_file():
            with open(checkpoint_config_path) as config_file:
                checkpoint_config = json.load(config_file)
            for key, value in {**checkpoint_config, **checkpoint_config.get("text_config", {})}.items():
                hparams.setdefault(key, value)
        # Recent `transformers` keeps the base of the rotary embedding in `rope_parameters`, while the base class reads
        # the top-level `rope_theta` of older configurations (which older `transformers` also fills with a default that
        # the model does not use, so the nested one takes precedence).
        rope_parameters = hparams.get("rope_parameters") or {}
        if "rope_theta" in rope_parameters:  # type: ignore[operator]
            hparams["rope_theta"] = rope_parameters["rope_theta"]  # type: ignore[index]
        return hparams

    def _write_hyperparameters(self) -> None:
        """Write the metadata entries of the configuration, after the architecture prefix."""
        for rule in self.architecture_config.hyperparameters:
            if rule.key == "nextn_predict_layers" and self._extra_block_absent:
                continue  # The file has no MTP block, so it must not announce one (llama.cpp would look for it).
            value = self._resolve_hyperparameter(rule)
            if value is None and rule.optional:
                continue
            if value is None:
                raise KeyError(f"Could not find a value for the GGUF key `{rule.key}` in the model configuration.")
            key = f"{self.gguf_writer.arch}.{rule.key}"
            if rule.value_type == "uint32":
                self.gguf_writer.add_uint32(key, int(value))
            elif rule.value_type == "uint32_array":
                # Like `add_rope_dimension_sections`: `add_array` names the element type from the values.
                self.gguf_writer.add_array(key, [int(element) for element in value])
            elif rule.value_type == "uint64_array":
                # add_array would pick the element type from the values (int32 for small ones), so name it.
                self.gguf_writer.add_key_value(
                    key, [int(element) for element in value], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64
                )
            else:
                self.gguf_writer.add_array(key, [bool(element) for element in value])
            logger.info(f"gguf: {rule.key} = {value}")

    def set_vocab(self) -> None:
        tokens, token_types, pre_tokenizer = self.get_vocab_base(self.architecture_config.pre_tokenizer)
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre(pre_tokenizer)
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(token_types)
        special_vocab = gguf.SpecialVocab(self.tokenizer_dir, load_merges=True)
        special_vocab.add_to_gguf(self.gguf_writer)

    def skip_tensor(self, name: str, quant_info: dict[str, dict[str, str | int]]) -> bool:
        if name.endswith(self.architecture_config.skipped_tensor_suffixes):
            return True
        if name.removeprefix("model.").startswith(_VISION_PREFIX):
            return True
        return super().skip_tensor(name, quant_info)

    def transform_tensor(self, name: str, data_torch: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
        # The language model of a multimodal model is nested, while `gguf.TensorNameMap` knows the plain names.
        # `convert_hf_to_gguf.py` names the bias of the expert routing of every architecture like this.
        name = re.sub(r"\.e_score_correction_bias$", ".e_score_correction.bias", name)
        tensors = [(name.replace("language_model.", ""), data_torch)]
        for index, rule in enumerate(self.architecture_config.tensor_rules):
            tensors = [result for tensor in tensors for result in self._apply_rule(index, rule, *tensor)]
        for output_name, output_tensor in tensors:
            yield output_name, output_tensor.contiguous()

    def tensor_array(self, data_torch: torch.Tensor) -> np.ndarray:
        # `convert_hf_to_gguf.py` keeps the shape of the checkpoint, which the rules change where it differs.
        array = data_torch.numpy()
        if self._quantized_export:
            # llama-quantize rewrites every tensor with `ggml_n_dims`, which drops the trailing GGUF dimensions of size
            # one (leading in NumPy order): e.g. a [1, 2560] shared-expert gate is written as [2560].
            while array.ndim > 1 and array.shape[0] == 1:
                array = array[0]
        return array

    def _fill_expressions(self, name: str) -> str:
        """Replace each ``{expression}`` of a tensor name (as ``{num_hidden_layers}``) by its value."""
        return re.sub(
            r"\{([^{}]+)\}", lambda match: str(evaluate_expression(match.group(1), self._lookup_or_raise)), name
        )

    def _evaluate_numbers(self, entries: tuple[Any, ...]) -> list[int]:
        return [
            int(evaluate_expression(entry, self._lookup_or_raise)) if isinstance(entry, str) else int(entry)
            for entry in entries
        ]

    def _apply_rule(
        self, index: int, rule: TensorRule, name: str, data_torch: torch.Tensor
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Give the tensors that one rule makes of one tensor: itself, other tensors, or none while it is held back."""
        if rule.operation == "rename":
            if re.fullmatch(rule.pattern, name) is not None:
                name = self._fill_expressions(re.sub(rule.pattern, rule.replacement, name))
        elif rule.operation == "add_constant" and name.endswith(rule.suffix):
            if data_torch.dtype == torch.uint8:
                raise ValueError(f"A constant cannot be added to the quantized blocks of `{name}`.")
            data_torch = data_torch + rule.value
        elif rule.operation == "force_float32" and name.endswith(rule.suffix):
            if data_torch.dtype == torch.uint8:
                raise ValueError(f"The quantized blocks of `{name}` cannot be written as float32.")
            data_torch = data_torch.to(torch.float32)
        elif rule.operation == "force_float16" and name.endswith(rule.suffix) and self._quantized_export:
            if data_torch.dtype == torch.uint8:
                raise ValueError(f"The quantized blocks of `{name}` cannot be written as float16.")
            data_torch = data_torch.to(torch.float16)
        elif rule.operation == "force_bfloat16" and name.endswith(rule.suffix):
            if data_torch.dtype == torch.uint8:
                raise ValueError(f"The quantized blocks of `{name}` cannot be written as bfloat16.")
            # numpy has no bfloat16: the tensor is handed on as its raw 16-bit patterns, written as GGML BF16.
            data_torch = data_torch.to(torch.bfloat16).view(torch.int16)
            self._current_raw_dtype = gguf.GGMLQuantizationType.BF16
        elif rule.operation == "stack_experts":
            match = re.fullmatch(rule.pattern, name)
            if match is not None:
                yield from self._stack_expert(index, rule, match, data_torch)
                return
        elif rule.operation == "split":
            match = re.fullmatch(rule.pattern, name)
            if match is not None:
                yield from self._split(rule, match, data_torch)
                return
        elif rule.operation == "concat":
            yield from self._concat(index, rule, name, data_torch)
            return
        elif (
            rule.operation in ("reshape", "transpose", "elementwise", "squeeze")
            and re.fullmatch(rule.pattern, name) is not None
        ):
            if index in self.pre_encoded_rules.get(name, ()):
                # The exporter applied this rule to the floating point weight before encoding it (see
                # pre_encoding_rules): the blocks are already in the order of llama.cpp.
                pass
            elif data_torch.dtype == torch.uint8:
                if rule.operation == "elementwise" or self._current_raw_dtype is None:
                    raise ValueError(f"The quantized blocks of `{name}` cannot be reshaped, transposed or changed.")
                block_size, type_size = gguf.GGML_QUANT_SIZES[self._current_raw_dtype]
                data_torch = self._rearrange_blocks(rule, name, data_torch, block_size, type_size)
            elif rule.operation == "elementwise":
                data_torch = self._elementwise(rule, data_torch)
            elif rule.operation == "squeeze":
                data_torch = data_torch.squeeze() if rule.axis is None else data_torch.squeeze(rule.axis)
            elif rule.operation == "reshape":
                data_torch = data_torch.reshape(self._evaluate_numbers(rule.shape))
            else:
                data_torch = data_torch.permute(rule.dims)
        yield name, data_torch

    def _rearrange_blocks(
        self, rule: TensorRule, name: str, blocks: torch.Tensor, block_size: int, type_size: int
    ) -> torch.Tensor:
        """
        Reshape, transpose or squeeze a weight stored as GGUF blocks, moving whole blocks only.

        GGUF blocks run along the last axis: ``(..., K)`` weights are ``(..., K / block_size * type_size)`` bytes, each
        ``type_size`` bytes encoding ``block_size`` consecutive values. A rule that keeps every block whole can be done
        on the blocks, which gives the bytes that llama.cpp gets by encoding the rearranged weight (each block is
        encoded on its own): the rules that move whole rows, such as the reordering of the value heads of the rows of
        Qwen3.5 ``in_proj_qkv`` / ``in_proj_z`` / ``in_proj_a`` / ``in_proj_b``, and the rules that move groups of
        columns made of whole blocks, such as its ``out_proj`` columns (heads of 128 values) in a format of 32-value
        blocks. A rule that would cut blocks apart is refused; the exporter applies such rules before encoding.

        :param TensorRule rule: A ``reshape``, ``transpose`` or ``squeeze`` rule, with sizes in values.
        :param str name: The name of the tensor, for the error message.
        :param torch.Tensor blocks: The ``uint8`` blocks (any device, may be a ``meta`` tensor for a dry run).
        :param int block_size: Values per block.
        :param int type_size: Bytes per block.
        :return: The rearranged blocks, with the bytes of a row along the last axis.
        :raises ValueError: If the rule would cut a block apart.
        """
        # One element per block, its bytes on an extra last axis: (..., blocks per row, type_size).
        block_view = blocks.reshape(*blocks.shape[:-1], blocks.shape[-1] // type_size, type_size)
        leading_dims = block_view.dim() - 1
        if rule.operation == "reshape":
            shape = self._evaluate_numbers(rule.shape)
            values = blocks.numel() // type_size * block_size
            if -1 in shape:
                known = int(np.prod([size for size in shape if size != -1]))
                shape[shape.index(-1)] = values // known
            if shape[-1] % block_size != 0:
                raise ValueError(
                    f"Reshaping the quantized blocks of `{name}` to {shape} would cut its {block_size}-value blocks "
                    "apart; such a rule has to be applied before the weight is encoded."
                )
            block_view = block_view.reshape(*shape[:-1], shape[-1] // block_size, type_size)
        elif rule.operation == "transpose":
            dims = [dim % leading_dims for dim in rule.dims]
            if dims[-1] != leading_dims - 1:
                raise ValueError(
                    f"Transposing the quantized blocks of `{name}` with {list(rule.dims)} would move values across "
                    "blocks; such a rule has to be applied before the weight is encoded."
                )
            block_view = block_view.permute(*dims, leading_dims)
        elif rule.axis is None:
            # The last axis holds the blocks, never of size one in a weight: squeeze the others.
            block_view = block_view.reshape(
                *[size for size in block_view.shape[:-2] if size != 1], *block_view.shape[-2:]
            )
        else:
            block_view = block_view.squeeze(rule.axis % leading_dims)
        return block_view.reshape(*block_view.shape[:-2], -1)

    @classmethod
    def for_model_config(cls, model_config: dict[str, Any]) -> ConfigDrivenModelWriter | None:
        """
        A writer without files, to plan the export of a model whose architecture is described by a configuration (the
        rules of :py:meth:`pre_encoding_rules` need the configuration of the model only), or ``None``.

        :param dict model_config: The configuration of the model, as its exported JSON holds it.
        """
        architectures = model_config.get("architectures") or []
        if not architectures or ModelWriter._model_classes.get(architectures[0]) is not cls:
            return None
        writer = cls.__new__(cls)
        writer._model_json = {"config": model_config}
        writer.hparams = writer.load_hparams()
        writer.architecture_config = ARCHITECTURE_CONFIGS[architectures[0]]
        # The exporter plans with this writer before it encodes any weight, so a `gguf` that lacks a tensor fails here.
        check_gguf_supports_architecture_config(writer.architecture_config)
        writer._held_experts = {}
        return writer

    def pre_encoding_rules(self, name: str, shape: tuple[int, ...], block_size: int) -> tuple[int, ...]:
        """
        The rules that rearrange a weight in a way that cuts its GGUF blocks apart, which the exporter applies to the
        floating point weight before encoding it, as llama.cpp converts a checkpoint before ``llama-quantize`` encodes
        it. Example: the columns of Qwen3.5 ``out_proj`` are reordered by value head (128 values), which cuts the
        256-value blocks of ``Q4_K``, ``IQ4_XS`` and the ``IQ2`` formats (``_LinearAttentionVReorderBase`` of
        conversion/qwen.py). Only the reshape, transpose and squeeze rules that match the weight before any rule
        renames, splits, joins or stacks it are considered; the other rules work on whole rows.

        :param str name: The name of the weight in the model.
        :param tuple shape: Its shape, ``(..., K)``.
        :param int block_size: The number of values of a block of its GGUF format.
        :return: The indices of the rules, empty if the blocks can be rearranged after encoding.
        """
        name = name.replace("language_model.", "")
        indices = []
        for index, rule in enumerate(self.architecture_config.tensor_rules):
            pattern = getattr(rule, "pattern", None)
            matches = pattern is not None and re.fullmatch(pattern, name) is not None
            if rule.operation in ("rename", "split", "stack_experts") and matches:
                break
            if rule.operation == "concat" and any(re.fullmatch(part, name) for part in rule.parts):
                break
            if rule.operation in ("reshape", "transpose", "squeeze") and matches:
                indices.append(index)
        if not indices:
            return ()
        # A dry run on the shape of the blocks (one byte per block on a meta tensor) tells whether any rule cuts them.
        blocks = torch.empty(*shape[:-1], shape[-1] // block_size, dtype=torch.uint8, device="meta")
        try:
            for index in indices:
                blocks = self._rearrange_blocks(
                    self.architecture_config.tensor_rules[index], name, blocks, block_size, 1
                )
        except ValueError:
            return tuple(indices)
        return ()

    def apply_pre_encoding_rules(
        self, name: str, weight: torch.Tensor, indices: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the rules of :py:meth:`pre_encoding_rules` to the floating point weight.

        :param str name: The name of the weight in the model.
        :param torch.Tensor weight: The weight, ``(..., K)``.
        :param tuple indices: The rules.
        :return: The rearranged weight, with the shape of ``weight``, and the order of its columns (the original column
            of each column), with which the importance vector (imatrix) of the weight follows its columns.
        :raises ValueError: If the rules change the shape of the weight, or rearrange more than whole columns and rows.
        """
        name = name.replace("language_model.", "")
        # The rules also run on the index of each value, which tells where every value went.
        rearranged, positions = weight, torch.arange(weight.numel(), dtype=torch.float64).reshape(weight.shape)
        for index in indices:
            rule = self.architecture_config.tensor_rules[index]
            _, rearranged = next(self._apply_rule(index, rule, name, rearranged))
            _, positions = next(self._apply_rule(index, rule, name, positions))
        if tuple(rearranged.shape) != tuple(weight.shape):
            raise ValueError(f"The rules {list(indices)} change the shape of `{name}`, which has to keep its shape.")
        # Reduced in place: the full table of positions is the size of the weight in int64, so no second copy is made.
        columns = positions.long().reshape(-1, weight.shape[-1])
        del positions
        columns.remainder_(weight.shape[-1])
        if not bool((columns == columns[0]).all()):
            raise ValueError(f"The rules {list(indices)} of `{name}` move values across rows, not whole columns.")
        # `columns[0]` alone would be a view that keeps the whole `rows x K` int64 table alive for as long as the caller
        # holds the order (MiB per weight instead of KiB, for every reordered weight of the model): copy the one row.
        return rearranged.contiguous(), columns[0].clone()

    @staticmethod
    def _elementwise(rule: TensorRule, data_torch: torch.Tensor) -> torch.Tensor:
        # `neg_exp` is the only function (ELEMENTWISE_FUNCTIONS): the state matrix A of a state space layer.
        return -torch.exp(data_torch.float())

    def _split(
        self, rule: TensorRule, match: re.Match[str], data_torch: torch.Tensor
    ) -> Iterator[tuple[str, torch.Tensor]]:
        axis = (rule.axis or 0) % data_torch.dim()
        if data_torch.dtype == torch.uint8 and axis == data_torch.dim() - 1:
            raise ValueError(f"The quantized blocks of `{match.group(0)}` cannot be split along their last axis.")
        sizes = self._evaluate_numbers(rule.sizes)
        if -1 in sizes:
            sizes[sizes.index(-1)] = data_torch.shape[axis] - sum(size for size in sizes if size != -1)
        pieces = list(torch.split(data_torch, sizes, dim=axis))
        for output, piece in zip(rule.outputs, pieces, strict=True):
            yield self._fill_expressions(match.expand(output)), piece

    def _concat(
        self, index: int, rule: TensorRule, name: str, data_torch: torch.Tensor
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Hold a part until the tensors that complete it are there, then give them joined."""
        for part_index, part_pattern in enumerate(rule.parts):
            match = re.fullmatch(part_pattern, name)
            if match is None:
                continue
            axis = (rule.axis or 0) % data_torch.dim()
            if data_torch.dtype == torch.uint8 and axis == data_torch.dim() - 1:
                raise ValueError(f"The quantized blocks of `{name}` cannot be joined along their last axis.")
            key = (index, *sorted(match.groupdict().items()))
            held_parts = self._held_experts.setdefault(key, {})
            # The GGUF format of a part that is stored as blocks (None for a float part) is kept for the join below.
            held_parts[part_index] = (data_torch, self._current_raw_dtype if data_torch.dtype == torch.uint8 else None)
            if len(held_parts) == len(rule.parts):
                del self._held_experts[key]
                parts = [held_parts[i] for i in range(len(rule.parts))]
                joined_name = self._fill_expressions(match.expand(rule.replacement))
                tensors = self._with_common_format(parts)
                yield joined_name, torch.cat(tensors, dim=axis)
            return
        yield name, data_torch

    def _with_common_format(self, parts: list[tuple[torch.Tensor, Any]]) -> list[torch.Tensor]:
        """
        Give the tensors that are joined or stacked into one tensor a common format, which the joined tensor is written in.

        :param parts: Each tensor with its GGUF format, ``None`` for a float tensor (the format of the tensor that is
            being transformed is ``_current_raw_dtype``).
        """
        quantized_formats = {dtype for _, dtype in parts if dtype is not None}
        if not quantized_formats or (len(quantized_formats) == 1 and all(dtype is not None for _, dtype in parts)):
            # Floats only, or blocks of one format: they can sit next to each other as they are.
            if quantized_formats:
                self._current_raw_dtype = next(iter(quantized_formats))
            return [tensor for tensor, _ in parts]
        # A merged tensor has one type, and the blocks of a quantized part cannot sit next to the floats of another
        # (e.g. the layout keeps `block_inject_weight` or `in_proj_a/b` in float next to a quantized
        # `input_mix_weight_down`), nor next to blocks of another format (Q4_0 and IQ4_NL both have 18 bytes per
        # block, so they would join without error and be read as one format): decode the blocks, so that the merged
        # tensor is a float32 one that keeps every part exactly as it is stored (a float is not quantized behind the
        # user's back).
        self._current_raw_dtype = None  # the merged tensor is written as floats (see write_tensors)
        return [
            torch.from_numpy(gguf.quants.dequantize(tensor.numpy(), dtype))
            if dtype is not None
            else tensor.to(torch.float32)
            for tensor, dtype in parts
        ]

    def _stack_expert(
        self, index: int, rule: TensorRule, match: re.Match[str], data_torch: torch.Tensor
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Hold the weight of an expert until the layer has all of them, then give them stacked."""
        stack_key = (index, match.group("prefix"), match.group("projection"))
        held_experts = self._held_experts.setdefault(stack_key, {})
        # The GGUF format of an expert that is stored as blocks (None for a float one) is kept for the stack below,
        # because `_current_raw_dtype` is the format of the last expert only.
        held_experts[int(match.group("expert"))] = (
            data_torch,
            self._current_raw_dtype if data_torch.dtype == torch.uint8 else None,
        )
        number_of_experts = int(evaluate_expression(rule.num_experts, self._lookup_or_raise))
        if len(held_experts) == number_of_experts:
            del self._held_experts[stack_key]
            tensors = self._with_common_format([held_experts[expert] for expert in range(number_of_experts)])
            if rule.axis is None:
                yield f"{stack_key[1]}.{stack_key[2]}.weight", torch.stack(tensors, dim=0)
            else:
                # With `axis`, the numbered parts are joined along an existing axis instead of a new one, in the order
                # of their numbers: the n-gram embedding of Qwen3.8-Flash-Next is stored as `shard_0` ... `shard_127`
                # whose rows llama.cpp writes as one `per_layer_token_embd` (_place_ple_shard of conversion/qwen4exp.py).
                yield f"{stack_key[1]}.{stack_key[2]}.weight", torch.cat(tensors, dim=rule.axis)

    def write_tensors(self) -> None:
        super().write_tensors()
        # llama-quantize records the version of the block layout that the weights use. A floating point file has no
        # blocks, and convert_hf_to_gguf.py does not write it there, so only a quantized export gets the key. Whether the
        # export is quantized is known once the tensors are written, which is before the metadata goes to the file.
        if self._quantized_export:
            self.gguf_writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    def finish_tensors(self) -> None:
        if self._held_experts:
            raise ValueError(f"The tensors held back for {sorted(self._held_experts)} are incomplete.")


def register_architecture_config(config: ArchitectureConfig) -> None:
    """
    Make ``export_gguf`` write the models of the architectures of ``config`` with :py:class:`ConfigDrivenModelWriter`.
    Registering the same configuration again is allowed.

    :param ArchitectureConfig config: The configuration to register.
    :raises ValueError: If ``config.gguf_architecture`` is unknown to ``gguf``, or if another configuration or a writer
        written in code already serves one of its architectures.
    """
    if config.gguf_architecture not in gguf.MODEL_ARCH.__members__:
        raise ValueError(
            f"`gguf_architecture` {config.gguf_architecture!r} is not a `gguf.MODEL_ARCH` entry of the installed "
            "`gguf` package."
        )
    for architecture in config.architectures:
        if ARCHITECTURE_CONFIGS.get(architecture) == config:
            continue
        if architecture in ModelWriter._model_classes:
            raise ValueError(f"The architecture {architecture!r} already has a GGUF writer.")
        ARCHITECTURE_CONFIGS[architecture] = config
        ModelWriter._model_classes[architecture] = ConfigDrivenModelWriter


def register_architecture_configs(path: str | Path) -> list[str]:
    """
    Register the architecture configurations of a JSON file, or of every ``*.json`` file of a directory.

    :param Union[str, Path] path: The file or the directory.
    :return: The registered Hugging Face architectures.
    :rtype: list[str]
    """
    architectures: list[str] = []
    for config in load_architecture_configs(path):
        register_architecture_config(config)
        architectures.extend(config.architectures)
    return architectures
