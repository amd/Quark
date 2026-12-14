#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
The multi-token prediction (MTP) layer of Qwen3.5-like models for a GGUF export.

``transformers`` does not load the ``mtp.*`` tensors of these checkpoints (``_keys_to_ignore_on_load_unexpected``), while
llama.cpp writes the layer as the extra block ``blk.<num_hidden_layers>``. For a GGUF quantization,
:py:meth:`ModelQuantizer.quantize_model` adds it to the model first (:py:func:`load_dropped_mtp_layer`), so that it is
quantized and exported like the decoder layers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from quark.common.utils.import_utils import is_safetensors_available, is_transformers_available
from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.constants import GGUF_DTYPES
from quark.torch.quantization.model_transformation import is_layer_excluded

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QConfig
if is_safetensors_available():
    from safetensors import safe_open
if is_transformers_available():
    from transformers.utils import cached_file

logger = ScreenLogger(__name__)

_NO_RAISE = {"_raise_exceptions_for_missing_entries": False, "_raise_exceptions_for_connection_errors": False}
# A projection of one expert, for checkpoints that store the experts one by one (the FP8 ones).
_EXPERT_TENSOR = re.compile(
    r"^(?P<experts>.+\.experts)\.(?P<expert>\d+)\.(?P<projection>gate|up|down)_proj\.weight(?P<suffix>.*)$"
)


def _read_tensors(
    checkpoint_path: str | Path, prefix: str, revision: str | None, device: torch.device
) -> dict[str, torch.Tensor]:
    """
    Read the tensors that start with ``prefix`` from a local or Hugging Face safetensors checkpoint, at ``revision``
    (``None``: the default branch) for a Hugging Face one, onto ``device``.
    """
    index_file = cached_file(str(checkpoint_path), "model.safetensors.index.json", revision=revision, **_NO_RAISE)
    file_names = {"model.safetensors"}
    if index_file is not None:
        with open(index_file) as index:
            file_names = {file for name, file in json.load(index)["weight_map"].items() if name.startswith(prefix)}
    tensors: dict[str, torch.Tensor] = {}
    for file_name in sorted(file_names):
        checkpoint_file = cached_file(str(checkpoint_path), file_name, revision=revision, **_NO_RAISE)
        if checkpoint_file is None:
            if index_file is not None:
                # A silent skip would load an incomplete MTP layer.
                raise FileNotFoundError(
                    f"The shard {file_name!r} of {str(checkpoint_path)!r} has MTP tensors but cannot be read."
                )
            continue
        with safe_open(checkpoint_file, framework="pt", device=str(device)) as checkpoint:
            for name in checkpoint.keys():  # noqa: SIM118 (a safetensors file is not a dict)
                if name.startswith(prefix):
                    tensors[name] = checkpoint.get_tensor(name)
    return tensors


def load_dropped_mtp_layer(model: nn.Module, config: QConfig) -> None:
    """
    Add the MTP layer that ``transformers`` dropped when loading ``model`` (``_keys_to_ignore_on_load_unexpected``) when
    ``config`` quantizes weights to a GGUF format and does not exclude ``mtp.*``; otherwise leave the model as it is.

    The GGUF formats quantize weights only, which suits this layer: the forward of the model does not run it, so it gets
    no calibrated activation scales and no importance matrix.

    :param torch.nn.Module model: The model given to ``quantize_model``.
    :param QConfig config: The quantization configuration.
    """
    dropped = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or []
    if hasattr(model, "mtp") or not any(re.search(pattern, "mtp.") for pattern in dropped):
        return
    if not getattr(model.config.get_text_config(), "mtp_num_hidden_layers", 0):
        return  # The model is configured without an MTP layer.
    # Preparing the model rewrites `config.exclude` to the names of the modules it matched, which loses `mtp.*` while the
    # layer is not in the model, so a reused config keeps the patterns as set (see `remember_rewritten_exclude`), unless
    # `exclude` has been set or changed since.
    rewritten, contents, patterns = getattr(config, "_mtp_exclude", (None, None, None))
    if config.exclude is not rewritten or config.exclude != contents:
        patterns = list(config.exclude)
    config._mtp_exclude = (None, None, patterns)  # type: ignore[attr-defined]
    layer_configs = [config.global_quant_config, *config.layer_type_quant_config.values()]
    layer_configs += config.layer_quant_config.values()
    weights = [layer.weight for layer in layer_configs if layer.weight is not None]
    specs = [spec for weight in weights for spec in (weight if isinstance(weight, list) else [weight])]
    if not any(spec.dtype in GGUF_DTYPES for spec in specs):
        return
    # Only an exclude of the whole layer (`mtp.*`, `*mtp*`) matches the layer prefix itself; an exclude of single
    # projections is applied when the layer is quantized like the other modules.
    if is_layer_excluded("mtp.", patterns):
        return
    if _load_mtp_layer(model) and getattr(model, "_quark_preprocessed", False):
        # Imported here, like the FP8 integration below: importing `quark` must not load transformers model modules.
        from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

        # The decoder was preprocessed by the user (fused experts into per-expert linears); only the new layer still
        # has modules of the types it replaces.
        preprocess_for_quantization(model)


def remember_rewritten_exclude(config: QConfig) -> None:
    """After the model is prepared: record the list ``exclude`` was rewritten to, see ``load_dropped_mtp_layer``."""
    if hasattr(config, "_mtp_exclude"):
        config._mtp_exclude = (config.exclude, list(config.exclude), config._mtp_exclude[2])  # type: ignore[attr-defined]


def _load_mtp_layer(model: nn.Module) -> bool:
    """
    Add the MTP layer of the checkpoint ``model`` was loaded from (``config._name_or_path``, at the commit it was loaded
    from) as the submodule ``mtp``. The modules are built like ``transformers`` builds the decoder ones: the decoder layer
    class of a full-attention layer and the norm class of the model, and for a model loaded pre-quantized in FP8 the same
    module replacement, with its ``modules_to_not_convert``, so the layer is then handled like the decoder layers.
    Return whether the checkpoint had the layer.
    """
    decoder = model.get_decoder()
    # The layer goes where the last decoder layer is, and its tensors are read there.
    device = next((p.device for p in decoder.layers[-1].parameters() if p.device.type != "meta"), None)
    if device is None:
        raise ValueError("Cannot place the MTP layer: the last decoder layer has no loaded parameters.")
    checkpoint_path = model.config._name_or_path
    revision = getattr(model.config, "_commit_hash", None)
    tensors = {
        name.removeprefix("mtp."): tensor
        for name, tensor in _read_tensors(checkpoint_path, "mtp.", revision, device).items()
    }
    if not tensors:
        # For example a checkpoint saved after transformers dropped the layer.
        logger.warning(f"{str(checkpoint_path)!r} has no `mtp.*` tensors, so the GGUF file has no MTP block.")
        return False
    quantizer = getattr(model, "hf_quantizer", None)
    if quantizer is not None and type(quantizer).__name__ != "FineGrainedFP8HfQuantizer":
        raise NotImplementedError(f"The MTP layer of a model quantized by {type(quantizer).__name__} is not supported.")

    # transformers holds the experts of a layer fused, `gate_up_proj` being the gate rows then the up rows of each one;
    # the FP8 checkpoints store them one by one, with their scales.
    per_expert: dict[tuple[str, str], dict[str, dict[int, torch.Tensor]]] = {}
    for name in list(tensors):
        match = _EXPERT_TENSOR.match(name)
        if match is not None:
            projections = per_expert.setdefault((match["experts"], match["suffix"]), {})
            projections.setdefault(match["projection"], {})[int(match["expert"])] = tensors.pop(name)
    for (experts, suffix), projections in per_expert.items():
        indices = sorted(projections["down"])
        tensors[f"{experts}.gate_up_proj{suffix}"] = torch.stack(
            [torch.cat([projections["gate"][index], projections["up"][index]]) for index in indices]
        )
        tensors[f"{experts}.down_proj{suffix}"] = torch.stack([projections["down"][index] for index in indices])

    config = model.config.get_text_config()
    attention_index = next(index for index, layer in enumerate(decoder.layers) if hasattr(layer, "self_attn"))
    holder = nn.Module()  # names the layer `mtp`, as in `modules_to_not_convert`
    holder.config = model.config
    # Qwen3.8-Flash-Next has no final norm: its norms are of the class of the one of its mixer.
    norm_class = type(decoder.norm if hasattr(decoder, "norm") else decoder.hyper_connection_mixer.hc_norm)
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model.dtype)
    try:
        with torch.device("meta"):
            holder.mtp = mtp = nn.Module()
            for name in sorted({name.split(".")[0] for name in tensors}):
                if name == "layers":
                    count = 1 + max(int(key.split(".")[1]) for key in tensors if key.startswith("layers."))
                    layer_class = type(decoder.layers[attention_index])
                    mtp.layers = nn.ModuleList(layer_class(config, attention_index) for _ in range(count))
                elif name == "hyper_connection_mixer":  # Qwen3.8-Flash-Next
                    mtp.hyper_connection_mixer = type(decoder.hyper_connection_mixer)(config, use_combine=False)
                elif tensors[f"{name}.weight"].dim() == 2:
                    out_features, in_features = tensors[f"{name}.weight"].shape
                    setattr(mtp, name, nn.Linear(in_features, out_features, bias=False))
                else:
                    # Sized from the tensor: `pre_fc_norm_hidden` of Qwen3.8-Flash-Next spans its hyper-connection streams.
                    setattr(mtp, name, norm_class(tensors[f"{name}.weight"].shape[0], eps=config.rms_norm_eps))
    finally:
        torch.set_default_dtype(default_dtype)
    if quantizer is not None:
        # Imported here: `quantization/api.py` imports this module, and importing `quark` must not load the
        # transformers FP8 integration, which pulls in model and kernel modules.
        from transformers.integrations.finegrained_fp8 import replace_with_fp8_linear

        replace_with_fp8_linear(holder, quantizer.modules_to_not_convert, quantizer.quantization_config, True)

    targets = mtp.state_dict()
    # `strict` names every tensor of the checkpoint that the modules do not have, and the reverse.
    mtp.load_state_dict(
        {
            name: tensor.to(dtype=targets[name].dtype if name in targets else tensor.dtype)
            for name, tensor in tensors.items()
        },
        strict=True,
        assign=True,
    )
    # llama.cpp joins these in floating point into `nextn.eh_proj`, and quantizes the result.
    if hasattr(mtp, "fc_embedding"):
        if type(mtp.fc_embedding) is not nn.Linear or type(mtp.fc_hidden) is not nn.Linear:
            raise NotImplementedError("`mtp.fc_embedding` and `mtp.fc_hidden` are joined in floating point only.")
        weight = torch.cat([mtp.fc_embedding.weight, mtp.fc_hidden.weight], dim=1)
        del mtp.fc_embedding, mtp.fc_hidden
        mtp.fc = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
        mtp.fc.load_state_dict({"weight": weight}, assign=True)
    model.mtp = mtp
    return True
