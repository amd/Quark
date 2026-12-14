# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""File-to-file shared-scale groups.

``weight_scale_groups`` makes a set of sharded weight params -- one logical tensor stored as
``<module>.shard_<i>.weight`` -- share a single scale exported at ``<module>.weight_scale``,
instead of each shard getting its own per-tensor scale. The scale is computed over all shards
in a pre-pass.

The motivating case is a PLE n-gram *embedding* table. An explicitly-named weight is quantizable
even when it is an embedding (``layer_quant_config`` overrides file2file's Linear-only gate);
``weight_scale_groups`` additionally makes a weight's shards share one scale. Groups are set
on ``QConfig.weight_scale_groups``.
"""

import glob
import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file

from quark.torch.quantization.config.config import FP8E4M3PerTensorSpec, OCP_MXFP4Spec, QConfig, QLayerConfig
from quark.torch.quantization.file2file_quantization import (
    _shared_group_module_key,
    quantize_model_per_safetensor,
)

EMBED_MODULE = "model.language_model.tok.embed_ngram"
EMBED_SCALE = f"{EMBED_MODULE}.weight_scale"
FP8_MAX = 448.0


def _fp8_config() -> QConfig:
    """Global FP8 per-tensor for Linear weights; the embed group is explicitly FP8 too."""
    spec = FP8E4M3PerTensorSpec(observer_method="min_max", scale_type="float", is_dynamic=False).to_quantization_spec()
    return QConfig(
        global_quant_config=QLayerConfig(weight=spec),
        layer_quant_config={"*embed_ngram*": QLayerConfig(weight=spec)},
    )


def _write_model(model_dir: str) -> dict[str, torch.Tensor]:
    """Two shards: a 3-way sharded embed table (one shard holds a much larger value to make
    the global amax differ from every per-shard amax) plus ordinary Linear weights."""
    os.makedirs(model_dir, exist_ok=True)
    torch.manual_seed(0)
    # amax around 0.016
    small = lambda: (torch.arange(32).reshape(8, 4).float() - 16) * 0.001  # noqa: E731

    shard0 = small()
    shard1 = small()
    shard2 = small()
    shard2[0, 0] = 0.5  # global amax is 0.5, 30x any per-shard amax of shard0/shard1

    tensors = {
        f"{EMBED_MODULE}.shard_0.weight": shard0.bfloat16(),
        f"{EMBED_MODULE}.shard_1.weight": shard1.bfloat16(),
        f"{EMBED_MODULE}.shard_2.weight": shard2.bfloat16(),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(8, 8).bfloat16(),
        "model.layers.1.mlp.gate_proj.weight": torch.randn(8, 8).bfloat16(),
    }
    file_a = {
        k: v
        for k, v in tensors.items()
        if k.endswith((".shard_0.weight", ".shard_1.weight", "layers.0.mlp.gate_proj.weight"))
    }
    file_b = {k: v for k, v in tensors.items() if k not in file_a}
    save_file(file_a, os.path.join(model_dir, "model-00001-of-00002.safetensors"))
    save_file(file_b, os.path.join(model_dir, "model-00002-of-00002.safetensors"))

    weight_map = {
        k: ("model-00001-of-00002.safetensors" if k in file_a else "model-00002-of-00002.safetensors") for k in tensors
    }
    total = sum(v.numel() * v.element_size() for v in tensors.values())
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    with open(os.path.join(model_dir, "config.json"), "w") as f:
        json.dump({"model_type": "test", "torch_dtype": "bfloat16"}, f)
    return tensors


def _load_all(out_dir: str) -> dict[str, torch.Tensor]:
    """Load and merge every safetensors shard in ``out_dir`` into one ``name -> tensor`` dict."""
    merged: dict[str, torch.Tensor] = {}
    for path in glob.glob(os.path.join(out_dir, "*.safetensors")):
        merged.update(load_file(path))
    return merged


def _run_f2f(src: str, out: str, cfg: QConfig, weight_scale_groups: list[str] | None = None) -> None:
    """Run file2file on CPU, optionally with shared-scale groups set on the ``QConfig``."""
    if weight_scale_groups is not None:
        cfg.weight_scale_groups = weight_scale_groups
    quantize_model_per_safetensor(src, cfg, out, device="cpu")


def test_shared_group_module_key() -> None:
    """A ``.shard_<i>`` weight collapses to its logical module key; a plain weight keeps its own."""
    assert _shared_group_module_key(f"{EMBED_MODULE}.shard_7.weight") == EMBED_MODULE
    assert _shared_group_module_key("m.mlp.gate_proj.weight") == "m.mlp.gate_proj"


def test_named_embed_without_groups_gets_per_shard_scales(tmp_path) -> None:
    """Without weight_scale_groups, a *named* embedding is still quantized (layer_quant_config
    overrides the Linear-only gate) but each shard gets its OWN scale -- the per-shard layout
    that weight_scale_groups exists to replace with a single shared scale."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    _write_model(src)
    _run_f2f(src, out, _fp8_config())  # embed named in layer_quant_config, but no groups

    tensors = _load_all(out)
    for i in range(3):
        assert tensors[f"{EMBED_MODULE}.shard_{i}.weight"].dtype == torch.float8_e4m3fn
    # One scale PER shard, not a single module-level shared scale.
    scale_keys = sorted(k for k in tensors if "embed_ngram" in k and k.endswith("weight_scale"))
    assert scale_keys == [f"{EMBED_MODULE}.shard_{i}.weight_scale" for i in range(3)], scale_keys
    assert EMBED_SCALE not in tensors
    # The ordinary Linear weights still quantize to FP8 via the global scheme.
    assert tensors["model.layers.0.mlp.gate_proj.weight"].dtype == torch.float8_e4m3fn


def test_with_groups_embed_quantized_with_one_shared_scale(tmp_path) -> None:
    """With weight_scale_groups, the embed shards quantize to FP8 sharing one global ``[1]`` scale."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    source = _write_model(src)
    _run_f2f(src, out, _fp8_config(), weight_scale_groups=[f"{EMBED_MODULE}.shard_*.weight"])
    tensors = _load_all(out)

    for i in range(3):
        assert tensors[f"{EMBED_MODULE}.shard_{i}.weight"].dtype == torch.float8_e4m3fn

    # Exactly one scale for the whole logical embedding, at the module level
    scale_keys = [k for k in tensors if "embed_ngram" in k and k.endswith("weight_scale")]
    assert scale_keys == [EMBED_SCALE], scale_keys

    # The scale is stored as a rank-1 [1] tensor, not a rank-0 scalar. Inference
    # loaders register this buffer as torch.ones(1) and shape-check strictly (e.g. SGLang
    # qwen4_exp)
    assert tuple(tensors[EMBED_SCALE].shape) == (1,), tensors[EMBED_SCALE].shape

    # The scale is GLOBAL (amax over all shards / 448), not any per-shard amax
    global_amax = max(source[f"{EMBED_MODULE}.shard_{i}.weight"].abs().max().item() for i in range(3))
    scale = tensors[EMBED_SCALE].float().item()
    assert scale == pytest.approx(global_amax / FP8_MAX, rel=1e-2)
    per_shard0 = source[f"{EMBED_MODULE}.shard_0.weight"].abs().max().item() / FP8_MAX
    assert scale > 10 * per_shard0  # shard_0's own scale would be 30x smaller

    # Dequant (fp8 * shared_scale) reconstructs each shard within one fp8 step
    for i in range(3):
        deq = tensors[f"{EMBED_MODULE}.shard_{i}.weight"].float() * scale
        src_i = source[f"{EMBED_MODULE}.shard_{i}.weight"].float()
        assert torch.allclose(deq, src_i, atol=scale)

    assert tensors["model.layers.0.mlp.gate_proj.weight"].dtype == torch.float8_e4m3fn
    assert "model.layers.0.mlp.gate_proj.weight_scale" in tensors


def test_non_embedding_sharded_weight_shares_one_scale(tmp_path) -> None:
    """The mechanism is not embedding-specific: a sharded *non-embed* weight still shares one
    scale via the group. This proves ``weight_scale_groups`` groups on the ``.shard_`` layout,
    not on the module being an embedding."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    os.makedirs(src, exist_ok=True)
    mod = "model.language_model.layers.0.mlp.fused_proj"  # note: no "embed" in the name
    assert "embed" not in mod

    # amax around 0.012
    small = lambda: (torch.arange(24).reshape(6, 4).float() - 12) * 0.001  # noqa: E731
    s0, s1, s2 = small(), small(), small()
    s2[0, 0] = 0.4  # global amax is 0.4, 30x any per-shard amax
    src_tensors = {
        f"{mod}.shard_0.weight": s0.bfloat16(),
        f"{mod}.shard_1.weight": s1.bfloat16(),
        f"{mod}.shard_2.weight": s2.bfloat16(),
    }
    file_a = {k: v for k, v in src_tensors.items() if k.endswith((".shard_0.weight", ".shard_1.weight"))}
    file_b = {k: v for k, v in src_tensors.items() if k not in file_a}
    save_file(file_a, os.path.join(src, "model-00001-of-00002.safetensors"))
    save_file(file_b, os.path.join(src, "model-00002-of-00002.safetensors"))
    weight_map = {
        k: ("model-00001-of-00002.safetensors" if k in file_a else "model-00002-of-00002.safetensors")
        for k in src_tensors
    }
    total = sum(v.numel() * v.element_size() for v in src_tensors.values())
    with open(os.path.join(src, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f)
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump({"model_type": "test", "torch_dtype": "bfloat16"}, f)

    spec = FP8E4M3PerTensorSpec(observer_method="min_max", scale_type="float", is_dynamic=False).to_quantization_spec()
    cfg = QConfig(
        global_quant_config=QLayerConfig(weight=spec),
        layer_quant_config={"*fused_proj*": QLayerConfig(weight=spec)},
    )
    _run_f2f(src, out, cfg, weight_scale_groups=[f"{mod}.shard_*.weight"])
    tensors = _load_all(out)

    for i in range(3):
        assert tensors[f"{mod}.shard_{i}.weight"].dtype == torch.float8_e4m3fn
    scale_keys = [k for k in tensors if k.endswith("weight_scale")]
    assert scale_keys == [f"{mod}.weight_scale"], scale_keys
    assert tuple(tensors[f"{mod}.weight_scale"].shape) == (1,), tensors[f"{mod}.weight_scale"].shape

    global_amax = max(src_tensors[f"{mod}.shard_{i}.weight"].abs().max().item() for i in range(3))
    scale = tensors[f"{mod}.weight_scale"].float().item()
    assert scale == pytest.approx(global_amax / FP8_MAX, rel=1e-2)
    per_shard0 = src_tensors[f"{mod}.shard_0.weight"].abs().max().item() / FP8_MAX
    assert scale > 10 * per_shard0  # a per-shard scale would be 30x smaller


def _fp8_spec():
    """A per-tensor FP8-E4M3 weight quantization spec."""
    return FP8E4M3PerTensorSpec(observer_method="min_max", scale_type="float", is_dynamic=False).to_quantization_spec()


def test_group_without_layer_config_raises(tmp_path) -> None:
    """A declared group with no layer_quant_config entry must raise, not silently fall back to
    the global scheme and give each shard its own scale (the layout the group is meant to prevent)."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    _write_model(src)
    cfg = QConfig(global_quant_config=QLayerConfig(weight=_fp8_spec()))  # no layer_quant_config
    with pytest.raises(ValueError, match="no.*layer_quant_config"):
        _run_f2f(src, out, cfg, weight_scale_groups=[f"{EMBED_MODULE}.shard_*.weight"])


def test_block_scheme_group_raises(tmp_path) -> None:
    """A block/per-group scheme (MXFP4) in a shared-scale group must raise (one scalar scale cannot represent per-block scales)."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    _write_model(src)
    mxfp4 = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
    cfg = QConfig(
        global_quant_config=QLayerConfig(weight=_fp8_spec()),
        layer_quant_config={"*embed_ngram*": QLayerConfig(weight=mxfp4)},
    )
    with pytest.raises(NotImplementedError, match="per-tensor"):
        _run_f2f(src, out, cfg, weight_scale_groups=[f"{EMBED_MODULE}.shard_*.weight"])


def test_prequantized_fp8_source_group_raises(tmp_path) -> None:
    """A pre-quantized source weight in a group must raise with a clear message instead of
    crashing the observer."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    os.makedirs(src, exist_ok=True)
    mod = "model.language_model.tok.embed_ngram"
    tensors = {
        f"{mod}.shard_0.weight": torch.randn(6, 4).to(torch.float8_e4m3fn),
        f"{mod}.shard_1.weight": torch.randn(6, 4).to(torch.float8_e4m3fn),
    }
    save_file(
        {f"{mod}.shard_0.weight": tensors[f"{mod}.shard_0.weight"]},
        os.path.join(src, "model-00001-of-00002.safetensors"),
    )
    save_file(
        {f"{mod}.shard_1.weight": tensors[f"{mod}.shard_1.weight"]},
        os.path.join(src, "model-00002-of-00002.safetensors"),
    )
    weight_map = {
        f"{mod}.shard_0.weight": "model-00001-of-00002.safetensors",
        f"{mod}.shard_1.weight": "model-00002-of-00002.safetensors",
    }
    with open(os.path.join(src, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": 96}, "weight_map": weight_map}, f)
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump({"model_type": "test", "torch_dtype": "bfloat16"}, f)
    cfg = QConfig(
        global_quant_config=QLayerConfig(weight=_fp8_spec()),
        layer_quant_config={"*embed_ngram*": QLayerConfig(weight=_fp8_spec())},
    )
    with pytest.raises(NotImplementedError, match="pre-quantized source"):
        _run_f2f(src, out, cfg, weight_scale_groups=[f"{mod}.shard_*.weight"])


def test_f2f_gate_matches_normal_path_embedding_handling() -> None:
    """The f2f layer-config resolver agrees with the normal path's handling for embeds: a named
    embedding is quantized, an unnamed embedding is skipped, and a Linear falls through to global."""
    import copy

    import torch.nn as nn

    from quark.torch.quantization.file2file_quantization import _get_layer_quant_config_by_tensor_name
    from quark.torch.quantization.model_transformation import setup_config_per_layer

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(8, 4)  # name contains "embed" so the f2f heuristic matches the type
            self.q_proj = nn.Linear(4, 4)

    model = _M()
    named_modules = dict(model.named_modules())

    for embed_named in (True, False):
        lqc = {"embed": QLayerConfig(weight=_fp8_spec())} if embed_named else {}
        cfg = QConfig(global_quant_config=QLayerConfig(weight=_fp8_spec()), layer_quant_config=lqc)

        # Normal path writes per-module configs into module_configs (and mutates config.exclude).
        normal_configs: dict = {}
        setup_config_per_layer(copy.deepcopy(cfg), named_modules, normal_configs)
        normal_embed = "embed" in normal_configs
        normal_lin = "q_proj" in normal_configs

        # File-to-file resolver, on the corresponding .weight names.
        f2f_embed = (
            _get_layer_quant_config_by_tensor_name("embed.weight", cfg, tensor_loaded=model.embed.weight) is not None
        )
        f2f_lin = (
            _get_layer_quant_config_by_tensor_name("q_proj.weight", cfg, tensor_loaded=model.q_proj.weight) is not None
        )

        assert normal_embed == f2f_embed == embed_named  # embedding quantized iff explicitly named
        assert normal_lin == f2f_lin is True  # Linear always quantized (falls through to global)


def test_multi_device_request_falls_back_to_single_device(tmp_path) -> None:
    """Groups need one process to observe every shard, so a multi-device request falls back to a
    single device; otherwise the parallel workers would quantize each shard with its own scale."""
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    _write_model(src)
    cfg = _fp8_config()
    cfg.weight_scale_groups = [f"{EMBED_MODULE}.shard_*.weight"]
    quantize_model_per_safetensor(src, cfg, out, device=["cpu", "cpu"])

    tensors = _load_all(out)
    scale_keys = [k for k in tensors if "embed_ngram" in k and k.endswith("weight_scale")]
    assert scale_keys == [EMBED_SCALE], scale_keys
