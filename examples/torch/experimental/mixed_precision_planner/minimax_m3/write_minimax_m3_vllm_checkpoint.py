#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Write a vLLM-loadable MiniMax-M3 checkpoint for a planner run, without loading the model.

This is a MiniMax-M3-specific stopgap until Quark's safetensors export writes checkpoint-format names for
Transformers 5 models (it currently writes the in-memory names, which vLLM's MiniMax-M3 loader does not read).

It works on the source checkpoint shard by shard:

- The routed experts of every MoE layer the Plan quantizes (``w1``/``w2``/``w3`` of
  ``language_model.model.layers.N.block_sparse_moe.experts.E``) are quantized to the layer's scheme (``mxfp4`` or
  ``mxfp8_e4m3``) with Quark's own weight quantizer and packing, and written as ``weight`` + ``weight_scale``.
- The source's MXFP8 layers keep their bytes; only ``weight_scale_inv`` is renamed to ``weight_scale``.
- Every other tensor is copied unchanged.

``config.json`` gets a Quark ``quantization_config``: the Plan's scheme for each quantized expert layer, OCP MXFP8 (the
source format) for every other Linear, and the source's ``ignored_layers`` minus the quantized expert layers as
``exclude``. The result is read by vLLM's Quark loader; Quark's own ``import_model_from_safetensors`` cannot
reload it, because it expects the in-memory names.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import quark
from quark.experimental.torch.mixed_precision_planner import MixedPrecisionPlan
from quark.experimental.torch.mixed_precision_planner.hardware_capability import get_scheme_config
from quark.torch.quantization.file2file_quantization import _single_stage_quantize_weight

MODEL_TYPE = "minimax_m3_vl"
# Planner (Transformers in-memory) name of one routed-expert projection.
# Routed-expert schemes vLLM's Quark MoE loader reads: OCP MX FP4, and OCP MX FP8 (E4M3; needs a vLLM with Quark
# MXFP8 MoE support).
_EXPERT_SCHEMES = ("mxfp4", "mxfp8_e4m3")
_PLAN_EXPERT = re.compile(r"\.layers\.(\d+)\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$")
# Checkpoint name of one routed-expert weight.
_CHECKPOINT_EXPERT = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.w[123]\.weight$"
)
# Plain names in the source ``ignored_layers`` (``vision_tower``) are module prefixes; vLLM's Quark ``exclude``
# only matches exact names or ``re:`` patterns.
_REWRITTEN_FILES = ("config.json", "model.safetensors.index.json")
_PREFIX_IGNORES = ("lm_head", "model.embed_tokens", "multi_modal_projector", "patch_merge_mlp", "vision_tower")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model-dir", type=Path, required=True, help="Source MiniMax-M3 checkpoint.")
    parser.add_argument("--plan", type=Path, required=True, help="mixed_precision_plan.json of the planner run.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda", help="Device that quantizes the expert weights.")
    return parser.parse_args()


def quantized_moe_layers(plan: MixedPrecisionPlan) -> dict[int, str]:
    """MoE layer index -> scheme, for the layers whose routed experts the Plan quantizes."""
    schemes: dict[int, set[str]] = {}
    for entry in plan.payload.selected_candidate.assignment:
        match = _PLAN_EXPERT.search(entry.module_name)
        if match is None:
            if entry.scheme != "native":
                raise SystemExit(f"Only routed experts can be quantized here; {entry.module_name} is {entry.scheme}.")
            continue
        schemes.setdefault(int(match.group(1)), set()).add(entry.scheme)
    layers: dict[int, str] = {}
    for layer, used in sorted(schemes.items()):
        if len(used) != 1:
            raise SystemExit(f"MoE layer {layer} mixes schemes {sorted(used)}; vLLM needs one per layer.")
        (scheme,) = used
        if scheme == "native":
            continue
        if scheme not in _EXPERT_SCHEMES:
            raise SystemExit(
                f"MoE layer {layer} uses {scheme!r}; only {', '.join(_EXPERT_SCHEMES)} are supported here."
            )
        layers[layer] = scheme
    return layers


def mxfp8_layer_config() -> dict[str, Any]:
    """OCP MXFP8 (E8M0 scale per 32 inputs, dynamic MXFP8 activations): the source checkpoint's format.

    It is the planner's ``mxfp8_e4m3`` scheme, so the global config and the ``mxfp8_e4m3`` routed experts share one
    definition.
    """
    return get_scheme_config(MODEL_TYPE, "mxfp8_e4m3").to_dict()


def expert_layer_name(layer: int) -> str:
    return f"language_model.model.layers.{layer}.block_sparse_moe.experts"


def quantization_config(source_config: dict[str, Any], layers: dict[int, str]) -> dict[str, Any]:
    source = source_config.get("quantization_config") or {}
    if source.get("quant_method") != "mxfp8" or list(source.get("weight_block_size", [])) != [1, 32]:
        raise SystemExit(f"Expected an MXFP8 source checkpoint (block [1, 32]); got {source.get('quant_method')!r}.")
    quantized = {expert_layer_name(layer) for layer in layers}
    exclude = []
    for name in source["ignored_layers"]:
        if name in quantized:
            continue
        if name in _PREFIX_IGNORES:
            exclude.append(f"re:^{re.escape(name)}(\\..*)?$")
        else:
            exclude.append(name)
    missing = quantized - set(source["ignored_layers"])
    if missing:
        raise SystemExit(f"Expected the quantized expert layers to be BF16 (ignored) in the source: {sorted(missing)}.")
    return {
        "quant_method": "quark",
        "version": quark.__version__,
        "quant_mode": "eager_mode",
        "global_quant_config": mxfp8_layer_config(),
        "layer_quant_config": {
            expert_layer_name(layer): get_scheme_config(MODEL_TYPE, scheme).to_dict()
            for layer, scheme in sorted(layers.items())
        },
        "layer_type_quant_config": {},
        "exclude": exclude,
        "kv_cache_quant_config": {},
        "kv_cache_post_rope": False,
        "softmax_quant_spec": None,
        "algo_config": None,
        "export": {
            "kv_cache_group": [],
            "min_kv_scale": 0.0,
            "pack_method": "reorder",
            "weight_format": "real_quantized",
            "weight_merge_groups": None,
        },
    }


def convert_shard(path: Path, layers: dict[int, str], device: str) -> tuple[dict[str, torch.Tensor], int]:
    """Return the shard's output tensors and how many expert weights were quantized."""
    tensors: dict[str, torch.Tensor] = {}
    quantized = 0
    with safe_open(str(path), "pt") as handle:
        for key in handle.keys():  # noqa: SIM118 (safe_open handles are not iterable)
            tensor = handle.get_tensor(key)
            match = _CHECKPOINT_EXPERT.match(key)
            if match is not None and int(match.group(1)) in layers:
                weight_config = get_scheme_config(MODEL_TYPE, layers[int(match.group(1))]).weight
                out: dict[str, torch.Tensor] = {}
                _single_stage_quantize_weight(tensor.to(device), key, key[: -len(".weight")], weight_config, out, "")
                tensors.update({name: value.cpu().contiguous() for name, value in out.items()})
                quantized += 1
            elif key.endswith(".weight_scale_inv"):
                # Same UE8M0 bytes; Quark's MX layout names the scale ``weight_scale``.
                tensors[key.removesuffix("_inv")] = tensor
            else:
                tensors[key] = tensor
    return tensors, quantized


def write_minimax_m3_vllm_checkpoint(
    model_dir: Path, plan: MixedPrecisionPlan, output_dir: Path, *, device: str = "cuda"
) -> Path:
    """Write the vLLM-loadable checkpoint of ``plan`` for the MiniMax-M3 source checkpoint ``model_dir``."""
    layers = quantized_moe_layers(plan)
    source_config = json.loads((model_dir / "config.json").read_text())
    config = dict(source_config)
    config["quantization_config"] = quantization_config(source_config, layers)
    num_experts = source_config.get("text_config", source_config).get("num_local_experts")

    output_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = {}
    total_quantized = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors, quantized = convert_shard(model_dir / shard, layers, device)
        save_file(tensors, str(output_dir / shard), metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tensors, shard))
        total_quantized += quantized
        print(f"{shard}: {len(tensors)} tensors, {quantized} expert weights quantized", flush=True)

    expected = len(layers) * 3 * num_experts if num_experts else None
    if expected is not None and total_quantized != expected:
        raise SystemExit(f"Quantized {total_quantized} expert weights, expected {expected}.")
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index.get("metadata", {}), "weight_map": dict(sorted(weight_map.items()))}, indent=2)
    )
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    for item in model_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in _REWRITTEN_FILES:
            shutil.copy2(item, output_dir / item.name)
    by_scheme = {
        scheme: sorted(layer for layer, used in layers.items() if used == scheme) for scheme in _EXPERT_SCHEMES
    }
    print(
        f"Wrote {output_dir}: routed experts {by_scheme} by MoE layer ({total_quantized} expert weights), "
        "MXFP8 elsewhere as in the source."
    )
    return output_dir


def main() -> None:
    args = parse_args()
    write_minimax_m3_vllm_checkpoint(
        args.model_dir, MixedPrecisionPlan.load(args.plan), args.output_dir, device=args.device
    )


if __name__ == "__main__":
    main()
