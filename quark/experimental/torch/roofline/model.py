#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Layer-addressable model metadata, extracted without reading checkpoint weights."""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch.nn as nn

from quark.common.utils.import_utils import (
    is_accelerate_available,
    is_safetensors_available,
    is_transformers_available,
    is_transformers_version_higher_or_equal,
)

from .quant_config import LayerConfigResolver, first_tensor_config, load_quant_config, tensor_payload


def load_model_skeleton(model_path: str, *, trust_remote_code: bool = False) -> nn.Module:
    """Build a metadata-only model in its declared dtype for roofline and search.

    Multimodal checkpoints can declare dtype only in ``text_config``. Pass it
    explicitly so BF16 weights are counted as two bytes per element.

    :param model_path: Hugging Face directory or model identifier.
    :param trust_remote_code: Forwarded to Hugging Face config and model loading.
    :return: Model with parameters on the meta device in the declared dtype.
    :raises ImportError: If Accelerate or Transformers is not installed.
    """
    if not is_accelerate_available() or not is_transformers_available():
        raise ImportError("Loading a roofline model skeleton requires accelerate and transformers.")

    from accelerate import init_empty_weights
    from transformers import AutoConfig

    from quark.torch.utils.llm.device_mapping import _resolve_model_class

    if is_transformers_version_higher_or_equal("5.0"):
        from transformers.initialization import no_init_weights
    else:
        from transformers.modeling_utils import no_init_weights

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code, attn_implementation="eager")
    model_dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if model_dtype is None:
        text_config = getattr(config, "text_config", None)
        model_dtype = getattr(text_config, "dtype", None) or getattr(text_config, "torch_dtype", None)
    dtype_kwargs = {"torch_dtype": model_dtype} if model_dtype is not None else {}
    model_class = _resolve_model_class(config)  # type: ignore[no-untyped-call]
    with no_init_weights(), init_empty_weights():
        return model_class.from_config(config, trust_remote_code=trust_remote_code, **dtype_kwargs)


@dataclass(frozen=True)
class LinearOpMeta:
    """Identical Linear shapes, retaining every full module name and native dtype."""

    name: str
    partition: str
    in_features: int
    out_features: int
    native_weight_bpe: float
    repeat: int = 1
    native_quant_mode: str = "native"
    module_names: tuple[str, ...] = ()
    module_type_names: tuple[str, ...] = ("torch.nn.modules.linear.Linear",)


@dataclass(frozen=True)
class ExpertProjectionMeta:
    """One expert weight or packed expert projection, with its Quark target name."""

    name: str
    config_name: str
    numel: int
    native_weight_bpe: float
    module_type_names: tuple[str, ...] = ("torch.nn.modules.linear.Linear",)
    native_quant_mode: str = "native"
    packed: bool = False
    quantizable: bool = True


@dataclass(frozen=True)
class MoeOpMeta:
    """One routed MoE block; precision is resolved independently for every projection."""

    name: str
    projections: tuple[ExpertProjectionMeta, ...]
    num_experts: int
    experts_per_tok: int
    hidden_size: int
    intermediate_size: int


@dataclass(frozen=True)
class AttentionOpMeta:
    """One modeled full-attention core and its actual K/V projection sources.

    Layer identity and geometry stay together when other attention types are
    omitted. A shared K/V projection can supply both cache tensors; those
    tensors are still counted separately. A positive ``kv_lora_rank`` selects
    supported DeepSeek compressed MLA: K/V sources then describe the latent
    and RoPE cache payloads, both produced by ``kv_a_proj_with_mqa``.
    """

    name: str
    layer_index: int
    num_attention_heads: int
    num_kv_heads: int
    qk_head_dim: int
    v_head_dim: int
    k_proj_name: str = ""
    v_proj_name: str = ""
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0

    @property
    def mla_projection_names(self) -> tuple[str, ...]:
        """Return the exact projections replaced by the MLA runtime model."""
        if not self.kv_lora_rank:
            return ()
        query = ("q_a_proj", "q_b_proj") if self.q_lora_rank else ("q_proj",)
        return tuple(f"{self.name}.{suffix}" for suffix in (*query, "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"))

    def cache_bytes_per_token(self, k_bpe: float, v_bpe: float) -> float:
        """Return logical cache payload bytes, before any TP replication."""
        if self.kv_lora_rank:
            return self.kv_lora_rank * k_bpe + self.qk_rope_head_dim * v_bpe
        return self.num_kv_heads * (self.qk_head_dim * k_bpe + self.v_head_dim * v_bpe)


@dataclass(frozen=True)
class ModelPerfMeta:
    """Named operator geometry, source precision and native byte diagnostics.

    ``linear_ops`` retains full module identities within shape groups;
    ``moe_ops`` retains projections within each routed block. These are the
    inputs to standard QConfig resolution. Exclusions are applied later, so
    this metadata can be reused with different layer assignments.
    ``attention_ops`` binds each modeled core's geometry and K/V config names
    to its actual decoder layer, independently of projection shape grouping.

    Partition byte totals and ``moe_expert_fixed_*`` also support historical
    callers of ``mix_precision.perf_roofline``. Partition names label
    diagnostics and never select precision in the standard calculator.
    """

    native_dtype_bytes: float  # representative native bytes (for KV cache fallback)
    num_layers: int
    hidden_size: int
    # KV cache geometry (per generated token, full-attention layers only).
    num_kv_heads: int
    head_dim: int
    full_attn_layers: int
    # Per-partition element counts (summed across all layers).
    self_attn_numel: int
    linear_attn_numel: int
    mlp_dense_numel: int
    moe_expert_numel: int
    # Per-partition native byte budgets (actual per-module dtype, summed).
    self_attn_bytes_native: int  # QKV+O projections (full_attn)
    linear_attn_bytes_native: int  # linear_attn layers (gated linear)
    mlp_dense_bytes_native: int  # always-active dense MLP
    moe_expert_bytes_native: int  # routed-expert pool (full)
    other_bytes_native: int  # excluded modules + embeddings/norms/router/vision
    # MoE shape (0 for dense).
    num_experts: int
    experts_per_tok: int
    # Shared-expert (always-active dense) partition. Defaulted so legacy meta
    # objects without shared experts contribute no shared-expert bytes; scored
    # by ``shared_expert_mode`` because it is part of the search space.
    shared_expert_numel: int = 0
    shared_expert_bytes_native: int = 0
    # Bottom-up op geometry. Defaults keep manually constructed legacy meta
    # objects source-compatible and trigger the aggregate fallback.
    num_attention_heads: int = 0
    moe_intermediate_size: int = 0
    moe_layers: int = 0
    # Full-attention head dims. MLA models split QK (qk_nope+qk_rope) from V
    # (v_head_dim); non-MLA models leave these 0 and reuse ``head_dim``.
    qk_head_dim: int = 0
    v_head_dim: int = 0
    # Gated-Delta linear-attention geometry (0 for models without it).
    linear_attn_layers: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_ops: tuple[LinearOpMeta, ...] = ()
    # Routed-expert weights excluded from quantization remain native while
    # still participating in top-k FusedMoE traffic. Zero means all routed
    # expert weights are eligible for ``routed_moe_mode``.
    moe_expert_fixed_numel: int = 0
    moe_expert_fixed_bytes_native: int = 0
    moe_native_quant_mode: str = "native"
    moe_ops: tuple[MoeOpMeta, ...] = ()
    # Full-attention layers only, in decoder order. Retained for legacy callers.
    attention_kv_names: tuple[tuple[str, str], ...] = ()
    attention_ops: tuple[AttentionOpMeta, ...] = ()
    # Standard source specs are stored once rather than copied into every expert.
    # Only operators with native_quant_mode="quark" consult them; materialized
    # dequantized tensors must not inherit stale checkpoint quantization metadata.
    source_quant_config: dict[str, Any] | None = None


def _unwrap_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Multimodal HF configs (Qwen3.5-VL, etc.) nest text fields under
    ``text_config``; the roofline math wants those flat. Prefer the
    nested block when present and merge top-level keys as fallback."""
    text = cfg.get("text_config")
    if isinstance(text, dict) and text.get("num_hidden_layers"):
        merged = dict(cfg)
        merged.update(text)
        return merged
    return cfg


def _resolve_native_dtype_bytes(cfg: dict[str, Any]) -> float:
    """Native activation/KV dtype bytes, floored at bf16.

    A pre-quantized checkpoint can store weights in FP8/FP4 while keeping its
    residual stream and unquantized KV cache in bf16. Per-module weight bytes
    are read directly from the loaded model, so this value is only the
    activation/KV fallback and must not inherit a sub-bf16 weight format.
    """
    tag = cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"
    tag = str(tag).strip().lower()
    if tag in {"float32", "fp32"}:
        return 4.0
    if tag in {"float16", "fp16", "bfloat16", "bf16"}:
        return 2.0
    return 2.0


def _kv_geometry_from_config(cfg: dict[str, Any]) -> dict[str, int]:
    """Extract KV-cache / MoE geometry scalars from a (flattened) HF config.

    These don't depend on ``exclude_patterns`` — they describe attention
    shape and expert routing, used by the KV term and the MoE
    activated-fraction. Shared with the model-based meta builder.
    """
    hidden = int(cfg.get("hidden_size") or 0)
    layers = int(cfg.get("num_hidden_layers") or 0)
    num_attn_heads = int(cfg.get("num_attention_heads") or 0)
    num_kv_heads = int(cfg.get("num_key_value_heads") or num_attn_heads or 0)
    # These scalar fallbacks describe full attention. Gemma's sliding layers
    # use head_dim/num_key_value_heads, while its full layers can use global
    # geometry. Alternate K/V heads apply only when that projection is shared.
    if cfg.get("attention_k_eq_v"):
        num_kv_heads = int(cfg.get("num_global_key_value_heads") or num_kv_heads)
    head_dim = int(
        cfg.get("global_head_dim") or cfg.get("head_dim") or (hidden // num_attn_heads if num_attn_heads else 0)
    )
    # MLA (DeepSeek-V3 / Kimi) has no ``head_dim`` and uses asymmetric QK vs V
    # dims: QK score dim = qk_nope + qk_rope, V dim = v_head_dim. Non-MLA models
    # share one dim, so both fall back to ``head_dim``.
    qk_nope = int(cfg.get("qk_nope_head_dim") or 0)
    qk_rope = int(cfg.get("qk_rope_head_dim") or 0)
    qk_head_dim = (qk_nope + qk_rope) if (qk_nope or qk_rope) else head_dim
    v_head_dim = int(cfg.get("v_head_dim") or 0) or head_dim
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        full_attn = sum(1 for t in layer_types if t == "full_attention")
        linear_attn = sum(1 for t in layer_types if t == "linear_attention")
    else:
        full_attn = layers
        linear_attn = 0
    linear_num_key_heads = int(cfg.get("linear_num_key_heads") or 0)
    linear_num_value_heads = int(cfg.get("linear_num_value_heads") or 0)
    linear_key_head_dim = int(cfg.get("linear_key_head_dim") or 0)
    linear_value_head_dim = int(cfg.get("linear_value_head_dim") or 0)
    num_experts = int(cfg.get("num_experts") or cfg.get("n_routed_experts") or cfg.get("num_local_experts") or 0)
    experts_per_tok = int(cfg.get("num_experts_per_tok") or cfg.get("num_selected_experts") or 0)
    intermediate_size = int(cfg.get("intermediate_size") or 0)
    moe_intermediate_size = int(cfg.get("moe_intermediate_size") or 0)
    if num_experts > 0 and moe_intermediate_size <= 0:
        moe_intermediate_size = intermediate_size
    return {
        "hidden": hidden,
        "layers": layers,
        "num_attention_heads": num_attn_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "qk_head_dim": qk_head_dim,
        "v_head_dim": v_head_dim,
        "full_attn_layers": full_attn,
        "linear_attn_layers": linear_attn,
        "linear_num_key_heads": linear_num_key_heads,
        "linear_num_value_heads": linear_num_value_heads,
        "linear_key_head_dim": linear_key_head_dim,
        "linear_value_head_dim": linear_value_head_dim,
        "num_experts": num_experts,
        "experts_per_tok": experts_per_tok,
        "moe_intermediate_size": moe_intermediate_size,
    }


def _is_shared_expert(name: str) -> bool:
    """Return True for a shared-expert Linear (an always-active dense MLP)."""
    return any(part in {"shared_expert", "shared_experts"} for part in name.lower().split("."))


def _routed_expert_scope(name: str) -> str | None:
    """Return the containing MoE block for a routed-expert Linear name."""
    parts = name.lower().split(".")
    if _is_shared_expert(name):
        return None
    for index, part in enumerate(parts):
        if part in {"expert", "experts"}:
            return ".".join(parts[:index]) or part
    return None


def _linear_runtime_weight_storage(module: nn.Linear) -> tuple[set[int], int]:
    """Return direct weight-state tensor ids and exact runtime storage bytes.

    Compressed-tensors replaces ``weight`` with module-local tensors such as
    ``weight_packed`` and ``weight_scale``. Count those tensors directly so a
    mixed-format checkpoint keeps its per-module storage width, and mark every
    weight-state tensor as consumed so it cannot fall through into ``other``.
    ``weight_shape`` is loader metadata kept on CPU, not per-token HBM traffic.
    """
    tensor_ids: set[int] = set()
    runtime_bytes = 0
    direct_tensors = [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]
    for tensor_name, tensor in direct_tensors:
        if tensor_name != "weight" and not tensor_name.startswith("weight_"):
            continue
        tensor_id = id(tensor)
        if tensor_id in tensor_ids:
            continue
        tensor_ids.add(tensor_id)
        if tensor_name == "weight_shape":
            continue
        runtime_bytes += int(tensor.numel() * tensor.element_size())
    return tensor_ids, runtime_bytes


def _module_type_names(module: nn.Module) -> tuple[str, ...]:
    return tuple(f"{cls.__module__}.{cls.__qualname__}" for cls in type(module).__mro__)


def _infer_partition(name: str) -> str:
    """Labels are diagnostic only; QConfig resolution never depends on them."""
    if _is_shared_expert(name):
        return "shared_expert"
    if _routed_expert_scope(name) is not None:
        return "routed_moe"
    if ".linear_attn." in name:
        return "linear_attn"
    if any(marker in name for marker in (".self_attn.", ".attention.", ".attn.")):
        return "self_attn"
    if any(marker in name for marker in (".mlp.", ".feed_forward.", ".ffn.")):
        return "dense_mlp"
    return "other"


def _compressed_mla_geometry(
    attention: nn.Module | None,
    cfg: dict[str, Any],
    projection_shape: Callable[[str], tuple[int, int] | None] | None = None,
) -> dict[str, int]:
    """Recognize dense DeepSeek MLA only when the actual projection shapes match."""
    if cfg.get("model_type") not in {"deepseek_v2", "deepseek_v3"}:
        return {}
    if cfg.get("index_topk") is not None or getattr(attention, "indexer", None) is not None:
        return {}
    latent = int(cfg.get("kv_lora_rank") or 0)
    query = int(cfg.get("q_lora_rank") or 0)
    nope = int(cfg.get("qk_nope_head_dim") or 0)
    rope = int(cfg.get("qk_rope_head_dim") or 0)
    value = int(cfg.get("v_head_dim") or 0)
    heads = int(cfg.get("num_attention_heads") or 0)
    hidden = int(cfg.get("hidden_size") or 0)
    if min(latent, nope, rope, value, heads, hidden) <= 0 or query < 0:
        return {}
    shapes = {
        "kv_a_proj_with_mqa": (hidden, latent + rope),
        "kv_b_proj": (latent, heads * (nope + value)),
        "o_proj": (heads * value, hidden),
    }
    if query:
        shapes.update(q_a_proj=(hidden, query), q_b_proj=(query, heads * (nope + rope)))
    else:
        shapes["q_proj"] = (hidden, heads * (nope + rope))
    for name, shape in shapes.items():
        if projection_shape is None:
            projection = getattr(attention, name, None)
            actual = (projection.in_features, projection.out_features) if isinstance(projection, nn.Linear) else None
        else:
            actual = projection_shape(name)
        if actual != shape:
            return {}
    return {
        "kv_lora_rank": latent,
        "q_lora_rank": query,
        "qk_nope_head_dim": nope,
        "qk_rope_head_dim": rope,
    }


def _load_attention_ops(
    model: nn.Module, cfg: dict[str, Any], geo: dict[str, int], named_modules: dict[str, nn.Module]
) -> tuple[AttentionOpMeta, ...]:
    """Bind each modeled decoder core to its own geometry and output config names."""
    if not is_safetensors_available():
        raise ImportError("Extracting roofline attention metadata requires safetensors.")

    from quark.torch.utils.per_block_runner.utils import infer_decoder_layers_path

    decoder_path = infer_decoder_layers_path(model)
    decoder_layers = named_modules.get(decoder_path)
    if not isinstance(decoder_layers, nn.ModuleList) or len(decoder_layers) != geo["layers"]:
        return ()
    layer_types = cfg.get("layer_types") or ["full_attention"] * geo["layers"]
    is_mla = bool(cfg.get("qk_nope_head_dim") or cfg.get("qk_rope_head_dim"))
    ops = []
    for index, layer in enumerate(decoder_layers):
        if layer_types[index] != "full_attention":
            continue
        prefix = f"{decoder_path}.{index}"
        child_name = next(
            (name for name in ("self_attn", "self_attention", "attention", "attn") if name in layer._modules),
            "",
        )
        attention = layer._modules.get(child_name)
        name = f"{prefix}.{child_name}" if child_name else prefix
        qk_dim, v_dim = geo["qk_head_dim"], geo["v_head_dim"]
        if not is_mla:
            qk_dim = int(getattr(attention, "head_dim", 0) or geo["head_dim"])
            v_dim = int(getattr(attention, "v_head_dim", 0) or cfg.get("v_head_dim") or qk_dim)
        kv_heads = int(getattr(attention, "num_key_value_heads", 0) or geo["num_kv_heads"])
        k_proj, v_proj = getattr(attention, "k_proj", None), getattr(attention, "v_proj", None)
        k_name = f"{name}.k_proj" if isinstance(k_proj, nn.Linear) else ""
        v_name = f"{name}.v_proj" if isinstance(v_proj, nn.Linear) else ""
        if not k_name and not v_name:
            # Phi-3 and other fused-QKV decoders cache separate K/V tensors
            # from the same projection output and its resolved output dtype.
            fused_name = next(
                (
                    suffix
                    for suffix in ("qkv_proj", "query_key_value")
                    if isinstance(getattr(attention, suffix, None), nn.Linear)
                ),
                "",
            )
            if fused_name:
                k_name = v_name = f"{name}.{fused_name}"
        if isinstance(k_proj, nn.Linear) and qk_dim and k_proj.out_features % qk_dim == 0:
            kv_heads = k_proj.out_features // qk_dim
        if not v_name and k_name and getattr(attention, "use_alternative_attention", False):
            # Gemma full attention derives K and V from k_proj, then applies
            # separate normalization/RoPE. Sharing the projection does not
            # remove either tensor from the logical cache traffic.
            v_name = k_name
        mla = _compressed_mla_geometry(attention, cfg)
        if mla:
            k_name = v_name = f"{name}.kv_a_proj_with_mqa"
            # kv_b expands one K/V pair per query head during fresh prefill.
            kv_heads = geo["num_attention_heads"]
        ops.append(
            AttentionOpMeta(name, index, geo["num_attention_heads"], kv_heads, qk_dim, v_dim, k_name, v_name, **mla)
        )
    return tuple(ops)


def load_model_metadata(
    model: nn.Module,
    *,
    layer_partitions: dict[str, str] | None = None,
) -> ModelPerfMeta:
    """Extract named Linear and expert geometry without allocating model weights.

    Exclusions belong to the supplied QConfig, not to this reusable metadata.
    All full module names survive shape grouping. Routed projections also keep
    their names and containing block, so different layers can use different
    weight and activation specifications.

    :param model: A structural model, normally constructed on the meta device.
    :param layer_partitions: Optional display labels supplied by a search adapter.
    :return: Geometry reusable across arbitrary standard Quark configurations.
    :raises ImportError: If Safetensors or Transformers is not installed.
    :raises ValueError: If model geometry or logical weight storage is unavailable.
    """
    if not is_transformers_available():
        raise ImportError("Extracting roofline model metadata requires transformers.")

    from quark.torch.utils.llm.config import get_quantization_config

    cfg_obj = getattr(model, "config", None)
    if cfg_obj is None:
        raise ValueError("Roofline requires a model config with attention and MoE geometry.")
    raw = cfg_obj.to_dict() if hasattr(cfg_obj, "to_dict") else dict(vars(cfg_obj))
    cfg = _unwrap_text_config(raw)
    geo = _kv_geometry_from_config(cfg)
    source_config = get_quantization_config(raw) or {}
    source_fp8 = source_config.get("quant_method") == "fp8" and cfg.get("expert_dtype") != "fp4"
    source_exclusions = [
        pattern for name in source_config.get("modules_to_not_convert") or [] for pattern in (name, f"{name}.*")
    ]
    source_quark = load_quant_config(source_config) if source_config.get("quant_method") == "quark" else None
    source_resolver = LayerConfigResolver(source_quark, exported=True) if source_quark is not None else None

    def source_storage(name: str, weight: Any, numel: int, storage: int, types: tuple[str, ...]) -> tuple[int, str]:
        if source_resolver is not None and weight is not None and (weight.is_meta or weight.element_size() == 1):
            layer = source_resolver.resolve(name, types)
            if layer is not None:
                width = tensor_payload(first_tensor_config(layer.weight), storage / numel)[0]
                # Packed U8 holds two FP4 weights. The declared logical payload,
                # not the storage container dtype, sets the analytical bandwidth.
                return min(storage, math.ceil(numel * width)), "quark"
        is_source_fp8 = (
            source_fp8
            and name.rsplit(".", 1)[-1] != "lm_head"
            and not any(fnmatch.fnmatch(name, pattern) for pattern in source_exclusions)
            and weight is not None
            and (weight.is_meta or weight.element_size() == 1)
        )
        if is_source_fp8:
            return (min(storage, numel) if weight.is_meta else storage), "fp8"
        return storage, "native"

    buckets = ("self_attn", "linear_attn", "mlp_dense", "moe_expert", "shared_expert")
    numel_by_partition = dict.fromkeys(buckets, 0)
    bytes_by_partition = dict.fromkeys(buckets, 0)
    other_bytes = 0
    consumed: set[int] = set()
    linear_groups: dict[tuple[Any, ...], list[str]] = {}
    expert_groups: dict[str, list[ExpertProjectionMeta]] = {}

    def count_weight(partition: str, numel: int, storage: int) -> None:
        nonlocal other_bytes
        key = {"dense_mlp": "mlp_dense", "routed_moe": "moe_expert"}.get(partition, partition)
        if key in numel_by_partition:
            numel_by_partition[key] += numel
            bytes_by_partition[key] += storage
        else:
            other_bytes += storage

    named_modules = dict(model.named_modules())
    for name, module in named_modules.items():
        if not isinstance(module, nn.Linear):
            continue
        numel = int(module.in_features * module.out_features)
        ids, storage = _linear_runtime_weight_storage(module)
        if not ids or storage <= 0 or numel <= 0:
            raise ValueError(f"Linear module {name!r} has no materialized or compressed runtime weight storage.")
        consumed.update(ids)
        storage, source_mode = source_storage(
            name, getattr(module, "weight", None), numel, storage, _module_type_names(module)
        )
        partition = (layer_partitions or {}).get(name, _infer_partition(name))
        scope = _routed_expert_scope(name)
        if scope is not None and geo["num_experts"] and geo["experts_per_tok"]:
            count_weight("routed_moe", numel, storage)
            expert_groups.setdefault(scope, []).append(
                ExpertProjectionMeta(name, name, numel, storage / numel, _module_type_names(module), source_mode)
            )
            continue
        count_weight(partition, numel, storage)
        leaf = name.rsplit(".", 1)[-1]
        key = (
            leaf,
            partition,
            module.in_features,
            module.out_features,
            storage / numel,
            source_mode,
            _module_type_names(module),
        )
        linear_groups.setdefault(key, []).append(name)

    # HF >= 5 may expose packed [E, ..., ...] expert Parameters instead of
    # per-expert Linears. The QConfig target is the actual container module.
    for name, param in model.named_parameters():
        if id(param) in consumed:
            continue
        scope = _routed_expert_scope(name)
        leaf = name.rsplit(".", 1)[-1].lower()
        if scope is None or param.ndim < 2 or "scale" in leaf or "bias" in leaf:
            continue
        if not geo["num_experts"] or not geo["experts_per_tok"]:
            raise ValueError(f"Missing expert routing geometry for {name!r}.")
        parent = name.rsplit(".", 1)[0]
        module = named_modules[parent]
        numel = int(param.numel())
        storage, source_mode = source_storage(
            parent, param, numel, numel * param.element_size(), _module_type_names(module)
        )
        count_weight("routed_moe", numel, storage)
        expert_groups.setdefault(scope, []).append(
            ExpertProjectionMeta(name, parent, numel, storage / numel, _module_type_names(module), source_mode, True)
        )
        consumed.add(id(param))

    # Routers implemented with F.linear have no nn.Linear child. They remain
    # native because functional quantization is outside this operator model.
    for name, param in model.named_parameters():
        if id(param) in consumed:
            continue
        low = name.lower()
        is_router = "router" in low or ".mlp.gate.weight" in low or ".block_sparse_moe.gate.weight" in low
        if not is_router or param.ndim != 2 or geo["num_experts"] not in param.shape:
            continue
        out_features, in_features = (int(value) for value in param.shape)
        if out_features != geo["num_experts"]:
            in_features, out_features = out_features, in_features
        key = ("router", "other", in_features, out_features, float(param.element_size()), "native", ())
        linear_groups.setdefault(key, []).append(name)
        other_bytes += int(param.numel() * param.element_size())
        consumed.add(id(param))

    other_bytes += sum(
        int(param.numel() * param.element_size()) for param in model.parameters() if id(param) not in consumed
    )
    linear_ops = tuple(
        LinearOpMeta(leaf, partition, in_features, out_features, bpe, len(names), source_mode, tuple(names), types)
        for (leaf, partition, in_features, out_features, bpe, source_mode, types), names in sorted(
            linear_groups.items()
        )
    )
    moe_ops = tuple(
        MoeOpMeta(
            name,
            tuple(projections),
            geo["num_experts"],
            geo["experts_per_tok"],
            geo["hidden"],
            geo["moe_intermediate_size"],
        )
        for name, projections in sorted(expert_groups.items())
    )
    if not linear_ops and not moe_ops:
        raise ValueError("No supported Linear or MoE operators found in model.")
    source_modes = {projection.native_quant_mode for op in moe_ops for projection in op.projections}
    attention_ops = _load_attention_ops(model, cfg, geo, named_modules)
    return ModelPerfMeta(
        native_dtype_bytes=_resolve_native_dtype_bytes(cfg),
        num_layers=geo["layers"],
        hidden_size=geo["hidden"],
        num_kv_heads=geo["num_kv_heads"],
        head_dim=geo["head_dim"],
        full_attn_layers=geo["full_attn_layers"],
        self_attn_numel=numel_by_partition["self_attn"],
        linear_attn_numel=numel_by_partition["linear_attn"],
        mlp_dense_numel=numel_by_partition["mlp_dense"],
        moe_expert_numel=numel_by_partition["moe_expert"],
        self_attn_bytes_native=bytes_by_partition["self_attn"],
        linear_attn_bytes_native=bytes_by_partition["linear_attn"],
        mlp_dense_bytes_native=bytes_by_partition["mlp_dense"],
        moe_expert_bytes_native=bytes_by_partition["moe_expert"],
        other_bytes_native=other_bytes,
        num_experts=geo["num_experts"],
        experts_per_tok=geo["experts_per_tok"],
        shared_expert_numel=numel_by_partition["shared_expert"],
        shared_expert_bytes_native=bytes_by_partition["shared_expert"],
        num_attention_heads=geo["num_attention_heads"],
        moe_intermediate_size=geo["moe_intermediate_size"],
        moe_layers=len(moe_ops),
        qk_head_dim=geo["qk_head_dim"],
        v_head_dim=geo["v_head_dim"],
        linear_attn_layers=geo["linear_attn_layers"],
        linear_num_key_heads=geo["linear_num_key_heads"],
        linear_num_value_heads=geo["linear_num_value_heads"],
        linear_key_head_dim=geo["linear_key_head_dim"],
        linear_value_head_dim=geo["linear_value_head_dim"],
        linear_ops=linear_ops,
        moe_ops=moe_ops,
        moe_native_quant_mode="fp8" if source_modes == {"fp8"} else "native",
        attention_kv_names=tuple((op.k_proj_name, op.v_proj_name) for op in attention_ops),
        attention_ops=attention_ops,
        source_quant_config=source_quark.to_dict() if source_quark is not None else None,
    )
