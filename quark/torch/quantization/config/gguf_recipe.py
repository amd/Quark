#
# Modifications copyright(c) 2026 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023-2026 The ggml authors
# SPDX-License-Identifier: MIT
#
# Type-selection rules ported from src/llama-quant.cpp of llama.cpp (https://github.com/ggml-org/llama.cpp),
# commit 7170cad4d02f7907517613931840cbb2367399a3.
#

"""
Per-tensor GGUF quantization types of the llama.cpp composite recipes.

Given a model shape and a recipe name (one of :py:data:`SUPPORTED_RECIPES`: the ``llama-quantize`` file types whose
formats all have a Quark kernel, from ``q4_0`` to ``q8_0``), :py:func:`build_gguf_recipe_plan` returns the GGUF type that ``llama-quantize``
assigns to each tensor, expressed as a base dtype plus a dictionary of module-name patterns that differ from it. The plan is pure data: it is meant to be turned into a Quark
``layer_quant_config`` by the caller.

The rules are a re-implementation of ``src/llama-quant.cpp`` (``tensor_get_category``, ``tensor_type_fallback``,
``llama_tensor_get_type_impl`` and ``llama_tensor_get_type``) of llama.cpp at commit
``7170cad4d02f7907517613931840cbb2367399a3``. Only the subset of rules that is reachable from the supported
recipes on dense, non-Falcon models is implemented. Architectures with additional rules are rejected instead of being
silently approximated.

Differences from a naive reading of the llama.cpp source that are worth knowing:

* A fused ``attn_qkv`` tensor is classified by llama.cpp as an "attn_v-like" tensor (``category_is_attn_v``), so it
  follows the ``attn_v`` rules (``q4_k_m``: Q6_K when ``use_more_bits``, else the base type). The dedicated
  ``ATTENTION_QKV`` branch (``q4_k_m`` -> Q5_K) of ``llama_tensor_get_type_impl`` is unreachable. Fused projections
  are not emitted by this module, which only produces patterns for separate ``q_proj``/``k_proj``/``v_proj``.
* The 70B ``attn_v`` bump is keyed on ``llm_type``, which each architecture loader sets from its own layer count, not
  on the architecture being Llama. It is implemented for ``llama`` (80 layers with ``n_head != n_head_kv``) and for
  ``qwen2``/``olmo`` (80 layers, unconditionally). ``deci`` and ``jais2`` also set it and are rejected rather than
  approximated. Mistral is a separate architecture in llama.cpp whose loader never sets it.
* The layer index of ``attn_v`` and ``ffn_down`` is assumed to equal the block index and their count the number of
  layers, which holds for dense models where every block has both tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from quark.torch.quantization.config.type import Dtype

SUPPORTED_RECIPES: tuple[str, ...] = (
    "q4_k_m",
    "q4_k_s",
    "q4_0",
    "q4_1",
    "iq4_nl",
    "iq4_xs",
    "q5_k_m",
    "q5_k_s",
    "q5_0",
    "q5_1",
    "q6_k",
    "q8_0",
)

_RECIPE_BASE_DTYPES: dict[str, Dtype] = {
    "q4_k_m": Dtype.gguf_q4_k,
    "q4_k_s": Dtype.gguf_q4_k,
    "q4_0": Dtype.gguf_q4_0,
    "q4_1": Dtype.gguf_q4_1,
    "iq4_nl": Dtype.gguf_iq4_nl,
    "iq4_xs": Dtype.gguf_iq4_xs,
    "q5_k_m": Dtype.gguf_q5_k,
    "q5_k_s": Dtype.gguf_q5_k,
    "q5_0": Dtype.gguf_q5_0,
    "q5_1": Dtype.gguf_q5_1,
    "q6_k": Dtype.gguf_q6_k,
    "q8_0": Dtype.gguf_q8_0,
}

_IQ4_RECIPES = ("iq4_nl", "iq4_xs")

# Mirrors `tensor_type_fallback` of llama.cpp, restricted to the types a Quark plan can contain.
_FALLBACK_DTYPES: dict[Dtype, Dtype] = {
    Dtype.gguf_q2_0: Dtype.gguf_q4_0,
    Dtype.gguf_q2_0_imatrix: Dtype.gguf_q4_0,
    Dtype.gguf_q4_k: Dtype.gguf_q5_0,
    Dtype.gguf_q5_k: Dtype.gguf_q5_1,
    Dtype.gguf_q6_k: Dtype.gguf_q8_0,
    Dtype.gguf_iq4_xs: Dtype.gguf_iq4_nl,
    # llama.cpp demotes every 256-value IQ format to IQ4_NL, so the IQ2 formats follow the same rule.
    Dtype.gguf_iq2_xxs: Dtype.gguf_iq4_nl,
    Dtype.gguf_iq2_xs: Dtype.gguf_iq4_nl,
    Dtype.gguf_iq2_s: Dtype.gguf_iq4_nl,
}

# HF `model_type` values that llama.cpp maps to LLM_ARCH_FALCON.
_FALCON_MODEL_TYPES = frozenset({"falcon", "refinedweb", "refinedwebmodel"})

# Architectures with recipe rules that are deliberately not implemented, with the llama.cpp rule that applies.
_UNSUPPORTED_MODEL_TYPE_RULES: dict[str, str] = {
    "glm5_next": "the LLM_ARCH_GLM5_NEXT rule keeping attn_q_a, attn_q_b and nextn.eh_proj at Q8_0",
    "muse_spark": "the LLM_ARCH_MUSE_SPARK rule promoting ffn_latent and attn_gate tensors to Q8_0",
    "bailingmoe3": "the LLM_ARCH_BAILINGMOE3 expert-tensor rules",
}

# HF `model_type` -> layer count at which llama.cpp sets `llm_type = LLM_TYPE_70B`, which triggers the attn_v bump.
# Each architecture loader of llama.cpp decides this on its own: `llama` only when the attention is grouped
# (`src/models/llama.cpp`, 80 layers), `qwen2` and `olmo` unconditionally (`src/models/{qwen2,olmo}.cpp`, 80 layers).
_70B_MODEL_TYPE_LAYERS: dict[str, int] = {"llama": 80, "qwen2": 80, "olmo": 80}
# Of those, the ones that additionally require grouped-query attention (n_head != n_head_kv).
_70B_MODEL_TYPES_REQUIRING_GQA = frozenset({"llama"})

# `deci` (80 layers) and `jais2` (68 layers) also set LLM_TYPE_70B, but are not covered by the rules above. Rejecting
# them is safer than silently skipping the attn_v bump, which would disagree with llama.cpp.
_UNSUPPORTED_70B_MODEL_TYPE_LAYERS: dict[str, int] = {"deci": 80, "jais2": 68}

_EXPERT_COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "num_routed_experts")


@dataclass(frozen=True)
class GgufTensorNames:
    """
    Module-name patterns of the tensors a recipe assigns a type to, defaulting to the Llama/Qwen naming convention.

    ``embedding`` and ``output`` are whole patterns. The remaining fields are suffixes: a rule that applies to every
    layer becomes ``"*.<suffix>"`` and a per-layer rule becomes ``"<layer_prefix>.<suffix>"``, where ``layer_prefix``
    is formatted with the layer index. Override this for architectures that name their projections differently.

    :param str embedding: Pattern of the token embedding.
    :param str output: Pattern of the output projection.
    :param str layer_prefix: Pattern of one transformer block, with a ``{layer_index}`` placeholder.
    :param str attention_query: Suffix of the query projection.
    :param str attention_key: Suffix of the key projection.
    :param str attention_value: Suffix of the value projection.
    :param str attention_output: Suffix of the attention output projection.
    :param str ffn_gate: Suffix of the feed-forward gate projection.
    :param str ffn_up: Suffix of the feed-forward up projection.
    :param str ffn_down: Suffix of the feed-forward down projection.
    """

    embedding: str = "*embed_tokens"
    output: str = "lm_head"
    layer_prefix: str = "*.layers.{layer_index}"
    attention_query: str = "self_attn.q_proj"
    attention_key: str = "self_attn.k_proj"
    attention_value: str = "self_attn.v_proj"
    attention_output: str = "self_attn.o_proj"
    ffn_gate: str = "mlp.gate_proj"
    ffn_up: str = "mlp.up_proj"
    ffn_down: str = "mlp.down_proj"


@dataclass(frozen=True)
class GgufModelShape:
    """
    Hyperparameters of a decoder-only model that influence the per-tensor GGUF type selection.

    :param int hidden_size: Embedding dimension (``n_embd``).
    :param int intermediate_size: Feed-forward dimension (``n_ff``), the input width of ``ffn_down``.
    :param int num_hidden_layers: Number of transformer blocks.
    :param int num_attention_heads: Number of query heads.
    :param int num_key_value_heads: Number of key/value heads.
    :param int head_dim: Dimension of one attention head. ``attn_output`` takes ``num_attention_heads * head_dim``
        input columns, which differs from ``hidden_size`` for some models (e.g. Gemma3).
    :param bool tie_word_embeddings: Whether the output projection shares the token embedding weight.
    :param str model_type: Hugging Face ``model_type``.
    :param int num_experts: Number of routed experts, 1 for dense models.
    """

    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    tie_word_embeddings: bool
    model_type: str
    num_experts: int = 1

    @classmethod
    def from_model_config(cls, model_config: Any) -> GgufModelShape:
        """
        Build a shape from a transformers ``PretrainedConfig``, a parsed ``config.json`` dictionary, or a module
        exposing such a config as ``.config``.

        Multimodal configs carrying a ``text_config`` are flattened so that the text decoder hyperparameters are used.
        ``moe_intermediate_size`` supplies the feed-forward width when ``intermediate_size`` is absent.
        ``num_key_value_heads`` defaults to ``num_attention_heads`` and ``tie_word_embeddings`` to ``False``, like the
        Llama writer of ``export_gguf`` and the Llama and Mistral configurations. A configuration whose model class ties
        the embeddings by default, such as Gemma, has to say so. ``head_dim`` defaults to
        ``hidden_size // num_attention_heads``.

        :param model_config: The model configuration, as described above.
        :raises ValueError: If a required hyperparameter is missing.
        """
        if isinstance(model_config, dict):
            raw_config = model_config
        elif hasattr(model_config, "config"):
            return cls.from_model_config(model_config.config)
        elif hasattr(model_config, "to_dict"):
            raw_config = model_config.to_dict()
        else:
            raise ValueError(
                f"Unsupported model config of type {type(model_config).__name__}: expected a transformers "
                "PretrainedConfig, a dict, or a module with a `.config` attribute."
            )

        merged_config = dict(raw_config)
        text_config = raw_config.get("text_config")
        if isinstance(text_config, dict):
            merged_config.update(text_config)
        elif text_config is not None and hasattr(text_config, "to_dict"):
            merged_config.update(text_config.to_dict())

        required_values: dict[str, int] = {}
        for hyperparameter in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads"):
            hyperparameter_value = merged_config.get(hyperparameter)
            if hyperparameter == "intermediate_size" and hyperparameter_value is None:
                hyperparameter_value = merged_config.get("moe_intermediate_size")
            if hyperparameter_value is None:
                raise ValueError(
                    f"The model config is missing the required hyperparameter `{hyperparameter}`, which is needed to derive "
                    "the GGUF quantization recipe."
                )
            required_values[hyperparameter] = int(hyperparameter_value)

        num_attention_heads = required_values["num_attention_heads"]
        num_key_value_heads = merged_config.get("num_key_value_heads")
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        head_dim = merged_config.get("head_dim")
        if head_dim is None:
            head_dim = required_values["hidden_size"] // num_attention_heads

        num_experts = 1
        for key in _EXPERT_COUNT_KEYS:
            expert_count = merged_config.get(key)
            if isinstance(expert_count, int):
                num_experts = max(num_experts, expert_count)

        tie_word_embeddings = merged_config.get("tie_word_embeddings")
        if tie_word_embeddings is None:
            tie_word_embeddings = False

        return cls(
            hidden_size=required_values["hidden_size"],
            intermediate_size=required_values["intermediate_size"],
            num_hidden_layers=required_values["num_hidden_layers"],
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(num_key_value_heads),
            head_dim=int(head_dim),
            tie_word_embeddings=bool(tie_word_embeddings),
            model_type=str(merged_config.get("model_type", "")),
            num_experts=num_experts,
        )


@dataclass(frozen=True)
class GgufRecipePlan:
    """
    Per-tensor GGUF dtypes of a recipe.

    :param str recipe: Recipe name.
    :param Dtype base_dtype: GGUF dtype of every tensor not listed in ``layer_dtypes``.
    :param dict[str, Dtype] layer_dtypes: Module-name glob to dtype, only for tensors that differ from ``base_dtype``,
        except the embedding (and, when tied to it, the output projection) which is always listed because embeddings
        never inherit the global config. The patterns use explicit layer indices, so they are mutually exclusive.
    :param list[str] exclude: Module names excluded from quantization, empty for the llama.cpp recipes. The output
        projection of a model with tied embeddings is not excluded: it shares its weight with the embedding and takes
        the embedding's dtype, as llama.cpp writes no ``output.weight`` for such models.
    """

    recipe: str
    base_dtype: Dtype
    layer_dtypes: dict[str, Dtype]
    exclude: list[str]


def use_more_bits(layer_index: int, num_layers: int) -> bool:
    """``use_more_bits`` of llama.cpp: the first and last eighth of the layers plus every third layer in between."""
    return (
        layer_index < num_layers // 8 or layer_index >= 7 * num_layers // 8 or (layer_index - num_layers // 8) % 3 == 2
    )


def tensor_type_fallback(tensor_name: str, num_columns: int, target_dtype: Dtype) -> Dtype:
    """
    ``tensor_type_fallback`` of llama.cpp: pick a compatible type if the row width is not a multiple of the block size.

    :param str tensor_name: Name used in error messages.
    :param int num_columns: Input width of the tensor (``ne[0]`` in ggml).
    :param Dtype target_dtype: The type selected by the recipe.
    :raises ValueError: If the fallback type still does not divide ``num_columns``. llama.cpp would store the tensor
        as F16, which cannot be expressed as a per-tensor dtype in Quark.
    """
    block_size = target_dtype.to_block_size()
    if num_columns % block_size == 0:
        return target_dtype

    # 32-element block types have no smaller block to demote to, they keep their type and fail the check below.
    fallback_dtype = _FALLBACK_DTYPES.get(target_dtype, target_dtype)
    fallback_block_size = fallback_dtype.to_block_size()
    if num_columns % fallback_block_size != 0:
        raise ValueError(
            f"Tensor '{tensor_name}' has {num_columns} input columns, which is not divisible by the block size "
            f"{block_size} of {target_dtype.value}, and the llama.cpp fallback type {fallback_dtype.value} "
            f"(block size {fallback_block_size}) does not divide it either. llama.cpp would store this tensor as "
            "F16, which Quark cannot emit per tensor."
        )
    return fallback_dtype


def _check_supported_architecture(shape: GgufModelShape) -> None:
    normalized_model_type = shape.model_type.lower().replace("-", "_")
    manual_hint = "You can still write `layer_quant_config` by hand."

    if normalized_model_type in _FALCON_MODEL_TYPES:
        raise NotImplementedError(
            "The llama.cpp recipes for Falcon (LLM_ARCH_FALCON) use different output, attn_output and ffn_down "
            f"rules, which are not implemented. {manual_hint}"
        )
    if shape.num_experts > 1:
        raise NotImplementedError(
            f"Mixture-of-experts models ({shape.num_experts} experts) are not supported: llama.cpp applies the "
            "n_expert > 1 / n_expert == 8 rules (e.g. Q8_0 attn_k and attn_v for 8 experts) and derives the layer "
            f"index of ffn tensors from their names. {manual_hint}"
        )
    if normalized_model_type in _UNSUPPORTED_MODEL_TYPE_RULES:
        raise NotImplementedError(
            f"Model type '{shape.model_type}' is not supported: it is subject to "
            f"{_UNSUPPORTED_MODEL_TYPE_RULES[normalized_model_type]} in llama.cpp. {manual_hint}"
        )
    if _UNSUPPORTED_70B_MODEL_TYPE_LAYERS.get(normalized_model_type) == shape.num_hidden_layers:
        raise NotImplementedError(
            f"Model type '{shape.model_type}' with {shape.num_hidden_layers} layers is not supported: llama.cpp "
            "assigns it LLM_TYPE_70B, which promotes Q3_K and Q4_K attn_v tensors to Q5_K, but the exact condition "
            f"of its loader is not implemented here. {manual_hint}"
        )


def _is_llama_cpp_70b(shape: GgufModelShape) -> bool:
    """Whether llama.cpp assigns ``LLM_TYPE_70B`` to this model."""
    normalized_model_type = shape.model_type.lower()
    expected_layers = _70B_MODEL_TYPE_LAYERS.get(normalized_model_type)
    if expected_layers is None or shape.num_hidden_layers != expected_layers:
        return False
    if normalized_model_type in _70B_MODEL_TYPES_REQUIRING_GQA:
        return shape.num_attention_heads != shape.num_key_value_heads
    return True


def _select_attention_value_dtype(recipe: str, base_dtype: Dtype, layer_index: int, shape: GgufModelShape) -> Dtype:
    """Type of ``attn_v`` of one layer. A fused ``attn_qkv`` follows the same rules in llama.cpp."""
    selected_dtype = base_dtype
    # `n_gqa()` of llama.cpp: query heads per key/value head, rounded down.
    query_heads_per_key_value_head = shape.num_attention_heads // shape.num_key_value_heads
    if recipe in _IQ4_RECIPES and query_heads_per_key_value_head >= 4:
        selected_dtype = Dtype.gguf_q5_k
    elif recipe in ("q4_k_m", "q5_k_m") and use_more_bits(layer_index, shape.num_hidden_layers):
        selected_dtype = Dtype.gguf_q6_k
    elif recipe == "q4_k_s" and layer_index < 4:
        selected_dtype = Dtype.gguf_q5_k

    # In the 70B model 8 heads share the same attn_v weights, so llama.cpp spends more bits on it.
    if _is_llama_cpp_70b(shape) and selected_dtype == Dtype.gguf_q4_k:
        selected_dtype = Dtype.gguf_q5_k
    return selected_dtype


def _select_ffn_down_dtype(
    recipe: str, base_dtype: Dtype, layer_index: int, shape: GgufModelShape, has_imatrix: bool
) -> Dtype:
    selected_dtype = base_dtype
    num_layers = shape.num_hidden_layers
    if recipe in ("q4_k_m", "q5_k_m"):
        if use_more_bits(layer_index, num_layers):
            selected_dtype = Dtype.gguf_q6_k
    elif recipe in _IQ4_RECIPES:
        # Only without an imatrix, as llama.cpp does.
        if not has_imatrix and layer_index < num_layers // 8:
            selected_dtype = Dtype.gguf_q5_k
    elif recipe == "q4_k_s":
        if layer_index < num_layers // 8:
            selected_dtype = Dtype.gguf_q5_k
    elif recipe in ("q4_0", "q5_0"):
        # Only with an imatrix: Q4_1 / Q5_1 go wrong on the first ffn_down layers without one, so llama.cpp keeps the
        # plain Q4_0 / Q5_0 result when no imatrix is given.
        if has_imatrix and layer_index < num_layers // 8:
            selected_dtype = Dtype.gguf_q4_1 if recipe == "q4_0" else Dtype.gguf_q5_1
    return selected_dtype


def _select_output_dtype(base_dtype: Dtype, shape: GgufModelShape) -> Dtype:
    """Type of ``output`` and of ``token_embd`` when the embeddings are tied."""
    if shape.hidden_size % base_dtype.to_block_size() != 0 or base_dtype == Dtype.gguf_q8_0:
        return Dtype.gguf_q8_0
    return Dtype.gguf_q6_k


def build_gguf_recipe_plan(
    recipe: str,
    shape: GgufModelShape,
    *,
    has_imatrix: bool = False,
    tensor_names: GgufTensorNames | None = None,
) -> GgufRecipePlan:
    """
    Compute the per-tensor GGUF dtypes of a llama.cpp recipe.

    :param str recipe: One of :py:data:`SUPPORTED_RECIPES`.
    :param GgufModelShape shape: Model hyperparameters.
    :param bool has_imatrix: Whether ``llama-quantize`` would be given an importance matrix. Defaults to ``False``.
        It only changes the ``ffn_down`` type of the ``q4_0``, ``q5_0``, ``iq4_nl`` and ``iq4_xs`` recipes.
    :param Optional[GgufTensorNames] tensor_names: Module-name patterns of the tensors, defaulting to the Llama/Qwen
        naming convention.
    :raises ValueError: If the recipe is unknown, or if a tensor has no compatible block type (llama.cpp would fall back
        to F16).
    :raises NotImplementedError: For architectures whose extra llama.cpp rules are not implemented.
    """
    if recipe not in _RECIPE_BASE_DTYPES:
        raise ValueError(f"Unknown GGUF recipe '{recipe}'. Supported recipes: {', '.join(SUPPORTED_RECIPES)}.")
    _check_supported_architecture(shape)

    names = tensor_names if tensor_names is not None else GgufTensorNames()
    base_dtype = _RECIPE_BASE_DTYPES[recipe]
    layer_dtypes: dict[str, Dtype] = {}
    exclude: list[str] = []

    def record(pattern: str, tensor_dtype: Dtype, num_columns: int, *, always: bool = False) -> None:
        final_dtype = tensor_type_fallback(pattern, num_columns, tensor_dtype)
        if always or final_dtype != base_dtype:
            layer_dtypes[pattern] = final_dtype

    # Output projection, and the token embedding when it is tied to it. An untied embedding keeps the base type.
    # The embedding is always listed: Quark treats nn.Embedding strictly, so it never inherits the global config.
    output_dtype = _select_output_dtype(base_dtype, shape)
    if shape.tie_word_embeddings:
        record(names.embedding, output_dtype, shape.hidden_size, always=True)
        # The tied output projection shares the embedding weight, and llama.cpp writes only `token_embd.weight` for a
        # tied model, as the embedding and as the output. The projection takes the embedding's type, so that it
        # computes with the encode the file holds (both layers quantize the same Parameter, unweighted).
        layer_dtypes[names.output] = layer_dtypes[names.embedding]
    else:
        record(names.embedding, base_dtype, shape.hidden_size, always=True)
        record(names.output, output_dtype, shape.hidden_size)

    # Roles whose type does not depend on the layer index (they can only deviate from the base through the fallback).
    attention_output_columns = shape.num_attention_heads * shape.head_dim
    uniform_roles: list[tuple[str, int]] = [
        (names.attention_query, shape.hidden_size),
        (names.attention_key, shape.hidden_size),
        (names.attention_output, attention_output_columns),
        (names.ffn_gate, shape.hidden_size),
        (names.ffn_up, shape.hidden_size),
    ]
    for suffix, num_columns in uniform_roles:
        record(f"*.{suffix}", base_dtype, num_columns)

    for layer_index in range(shape.num_hidden_layers):
        layer_prefix = names.layer_prefix.format(layer_index=layer_index)

        attention_value_dtype = _select_attention_value_dtype(recipe, base_dtype, layer_index, shape)
        record(f"{layer_prefix}.{names.attention_value}", attention_value_dtype, shape.hidden_size)

        ffn_down_dtype = _select_ffn_down_dtype(recipe, base_dtype, layer_index, shape, has_imatrix)
        record(f"{layer_prefix}.{names.ffn_down}", ffn_down_dtype, shape.intermediate_size)

    return GgufRecipePlan(recipe=recipe, base_dtype=base_dtype, layer_dtypes=layer_dtypes, exclude=exclude)
