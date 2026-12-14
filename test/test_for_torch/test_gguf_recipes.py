#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The llama.cpp composite recipes (``q4_k_m``, ``iq4_xs``, ...): per-tensor types and template configuration."""

import fnmatch
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version
from quark.torch import LLMTemplate, ModelQuantizer, export_gguf
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization.config.gguf_recipe import (
    GgufModelShape,
    GgufTensorNames,
    build_gguf_recipe_plan,
    tensor_type_fallback,
    use_more_bits,
)
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize

if is_gguf_available_and_minimum_version():
    import gguf
    from gguf.quants import dequantize

    from quark.torch.export.gguf_export.gguf_model_writer import GGUF_DTYPE_TO_GGML_TYPE, LlamaModelWriter, ModelWriter
    from quark.torch.export.gguf_export.utils import inverse_permute

transformers = pytest.importorskip("transformers")
LlamaConfig = transformers.LlamaConfig
LlamaForCausalLM = transformers.LlamaForCausalLM

SNAPSHOT_DIRECTORY = Path(__file__).parent / "data" / "gguf_recipes"
SNAPSHOT_MODEL_NAMES = [
    "qwen3-0.6b",
    "qwen3-14b",
    "gemma-3-4b-it",
    "meta-llama-3.1-70b-instruct",
]
SNAPSHOT_MODEL_TYPES = {
    "qwen3-0.6b": "qwen3",
    "qwen3-14b": "qwen3",
    "gemma-3-4b-it": "gemma3",
    "meta-llama-3.1-70b-instruct": "llama",
}
SNAPSHOT_RECIPES = {
    "Q4_0": "q4_0",
    "Q4_1": "q4_1",
    "Q4_K_S": "q4_k_s",
    "Q4_K_M": "q4_k_m",
    "IQ4_NL": "iq4_nl",
    "IQ4_XS": "iq4_xs",
    "Q5_K_M": "q5_k_m",
    "Q5_K_S": "q5_k_s",
    "Q5_0": "q5_0",
    "Q5_1": "q5_1",
    "Q6_K": "q6_k",
    "Q8_0": "q8_0",
}
ALL_RECIPES = [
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
]

# A small dense model whose dimensions are all multiples of 256, so that no fallback is triggered.
BASE_SHAPE = GgufModelShape(
    hidden_size=512,
    intermediate_size=1536,
    num_hidden_layers=16,
    num_attention_heads=8,
    num_key_value_heads=4,
    head_dim=64,
    tie_word_embeddings=False,
    model_type="llama",
)


def parse_snapshot(path: Path) -> tuple[dict[str, int], dict[str, tuple[str, dict[str, str]]]]:
    """Return the ``# n_embd=...`` header values and, per ``[FTYPE]`` section, the default type and the overrides."""
    header: dict[str, int] = {}
    sections: dict[str, tuple[str, dict[str, str]]] = {}
    current_overrides: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            for key, value in re.findall(r"(\w+)=(\d+)", line):
                header[key] = int(value)
            continue
        if line.startswith("["):
            ftype_token, default_type = line.split()
            current_overrides = {}
            sections[ftype_token.strip("[]")] = (default_type, current_overrides)
            continue
        tensor_name, tensor_type = line.split()
        current_overrides[tensor_name] = tensor_type
    return header, sections


def ggml_type_name(dtype: Dtype) -> str:
    """``Dtype.gguf_q4_k`` -> ``q4_k``; compared case-insensitively against the ``q4_K`` spelling of llama.cpp."""
    return dtype.value.removeprefix("gguf_")


def resolve_dtype(module_name: str, plan_base: Dtype, layer_dtypes: dict[str, Dtype]) -> Dtype:
    """Dtype of a module given the plan; asserts that at most one pattern matches."""
    matching_patterns = [pattern for pattern in layer_dtypes if fnmatch.fnmatch(module_name, pattern)]
    assert len(matching_patterns) <= 1, f"Patterns {matching_patterns} overlap on {module_name}"
    if matching_patterns:
        return layer_dtypes[matching_patterns[0]]
    return plan_base


def module_names_of_shape(shape: GgufModelShape) -> list[str]:
    """All quantizable linear/embedding module names of a llama-like decoder."""
    names = ["model.embed_tokens"]
    for layer_index in range(shape.num_hidden_layers):
        prefix = f"model.layers.{layer_index}"
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            names.append(f"{prefix}.self_attn.{projection}")
        for projection in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"{prefix}.mlp.{projection}")
    if not shape.tie_word_embeddings:
        names.append("lm_head")
    return names


def plan_dtypes_by_module(recipe: str, shape: GgufModelShape, **plan_kwargs: bool) -> dict[str, Dtype]:
    plan = build_gguf_recipe_plan(recipe, shape, **plan_kwargs)
    dtypes = {}
    for module_name in module_names_of_shape(shape):
        dtypes[module_name] = resolve_dtype(module_name, plan.base_dtype, plan.layer_dtypes)
    return dtypes


class TestSnapshotOracle:
    """
    Compare the recipes against the tensor types that ``llama-quantize`` selects in llama.cpp's snapshot files.

    The snapshots were generated without an imatrix, and the selected models have no tensor that goes through
    ``tensor_type_fallback`` in the 4-bit recipes, so ``head_dim`` (not present in the snapshot header, derived as
    ``n_embd // n_head``) is not observable here.
    """

    @pytest.mark.skipif(not is_gguf_available_and_minimum_version(), reason="gguf is not installed")
    @pytest.mark.parametrize("snapshot_recipe", list(SNAPSHOT_RECIPES))
    @pytest.mark.parametrize("model_name", SNAPSHOT_MODEL_NAMES)
    def test_plan_matches_llama_cpp_snapshot(self, model_name: str, snapshot_recipe: str):
        """
        Verify that every tensor gets the type recorded in the llama.cpp snapshot, with both name conventions mapped
        through the same ``gguf`` tensor name map as the Quark GGUF writer.

        :param str model_name: Snapshot file stem.
        :param str snapshot_recipe: Section name in the snapshot, e.g. ``Q4_K_M``.
        """
        header, sections = parse_snapshot(SNAPSHOT_DIRECTORY / f"{model_name}.schema")
        default_type, overrides = sections[snapshot_recipe]

        # The snapshot header has no tie flag: llama.cpp assumes tied embeddings until it sees `output.weight`.
        tie_word_embeddings = not any(
            "output.weight" in section_overrides for _, section_overrides in sections.values()
        )
        shape = GgufModelShape(
            hidden_size=header["n_embd"],
            intermediate_size=header["n_ff"],
            num_hidden_layers=header["n_layer"],
            num_attention_heads=header["n_head"],
            num_key_value_heads=header["n_head_kv"],
            head_dim=header["n_embd"] // header["n_head"],
            tie_word_embeddings=tie_word_embeddings,
            model_type=SNAPSHOT_MODEL_TYPES[model_name],
        )
        plan = build_gguf_recipe_plan(SNAPSHOT_RECIPES[snapshot_recipe], shape, has_imatrix=False)
        assert ggml_type_name(plan.base_dtype) == default_type.lower()

        name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, shape.num_hidden_layers)
        actual_types: dict[str, str] = {}
        for module_name in module_names_of_shape(shape):
            gguf_name = name_map.get_name(module_name)
            assert gguf_name is not None, module_name
            dtype = resolve_dtype(module_name, plan.base_dtype, plan.layer_dtypes)
            actual_types[f"{gguf_name}.weight"] = ggml_type_name(dtype)

        expected_types = {}
        for tensor_name in actual_types:
            expected_types[tensor_name] = overrides.get(tensor_name, default_type).lower()

        # Every override of the snapshot must refer to a tensor we modelled, otherwise the comparison is vacuous.
        modelled_override_names = set(overrides) & set(actual_types)
        assert modelled_override_names == set(overrides), set(overrides) - set(actual_types)
        assert actual_types == expected_types

    def test_untied_embedding_follows_base_type(self):
        """Snapshot sanity check: models with an `output.weight` keep `token_embd.weight` on the base type."""
        _, sections = parse_snapshot(SNAPSHOT_DIRECTORY / "qwen3-14b.schema")
        _, overrides = sections["Q4_K_M"]
        assert "token_embd.weight" not in overrides
        assert overrides["output.weight"] == "q6_K"


class TestUseMoreBits:
    @pytest.mark.parametrize(
        ("num_layers", "expected_layers"),
        [
            (8, {0, 3, 6, 7}),
            (16, {0, 1, 4, 7, 10, 13, 14, 15}),
            (32, {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30, 31}),
            (34, {0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 30, 31, 32, 33}),
        ],
    )
    def test_truth_table(self, num_layers: int, expected_layers: set[int]):
        """
        Verify ``use_more_bits`` against hand-computed layer sets (first eighth, last eighth, every third in between).

        :param int num_layers: Number of layers.
        :param set[int] expected_layers: Layers that get more bits.
        """
        selected_layers = {index for index in range(num_layers) if use_more_bits(index, num_layers)}
        assert selected_layers == expected_layers


class TestRecipeRoles:
    """Each recipe on each tensor role, for a model that never triggers the divisibility fallback."""

    @staticmethod
    def _layers_with(dtypes: dict[str, Dtype], suffix: str, expected: Dtype) -> set[int]:
        selected = set()
        for module_name, dtype in dtypes.items():
            if module_name.endswith(suffix) and dtype == expected:
                selected.add(int(module_name.split(".")[2]))
        return selected

    @pytest.mark.parametrize(
        ("recipe", "base_dtype"),
        [
            ("q4_k_m", Dtype.gguf_q4_k),
            ("q4_k_s", Dtype.gguf_q4_k),
            ("q4_0", Dtype.gguf_q4_0),
            ("q4_1", Dtype.gguf_q4_1),
            ("iq4_nl", Dtype.gguf_iq4_nl),
            ("iq4_xs", Dtype.gguf_iq4_xs),
            ("q5_k_m", Dtype.gguf_q5_k),
            ("q5_k_s", Dtype.gguf_q5_k),
            ("q5_0", Dtype.gguf_q5_0),
            ("q5_1", Dtype.gguf_q5_1),
            ("q6_k", Dtype.gguf_q6_k),
            ("q8_0", Dtype.gguf_q8_0),
        ],
    )
    def test_base_dtype_and_roles_without_overrides(self, recipe: str, base_dtype: Dtype):
        """
        Verify the base dtype and that q/k/o/gate/up projections never leave it.

        :param str recipe: Recipe name.
        :param Dtype base_dtype: Expected default dtype of the recipe.
        """
        plan = build_gguf_recipe_plan(recipe, BASE_SHAPE)
        assert plan.recipe == recipe
        assert plan.base_dtype == base_dtype
        assert plan.exclude == []
        dtypes = plan_dtypes_by_module(recipe, BASE_SHAPE)
        for module_name, dtype in dtypes.items():
            if module_name.endswith(("q_proj", "k_proj", "o_proj", "gate_proj", "up_proj")):
                assert dtype == base_dtype, module_name

    def test_q4_k_m_attention_value_and_ffn_down(self):
        """q4_k_m: attn_v and ffn_down are Q6_K on `use_more_bits` layers, Q4_K elsewhere."""
        dtypes = plan_dtypes_by_module("q4_k_m", BASE_SHAPE)
        more_bits_layers = {index for index in range(16) if use_more_bits(index, 16)}
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q6_k) == more_bits_layers
        assert self._layers_with(dtypes, "down_proj", Dtype.gguf_q6_k) == more_bits_layers
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q4_k) == set(range(16)) - more_bits_layers
        assert self._layers_with(dtypes, "down_proj", Dtype.gguf_q4_k) == set(range(16)) - more_bits_layers

    def test_q5_k_m_attention_value_and_ffn_down(self):
        """q5_k_m: attn_v and ffn_down are Q6_K on `use_more_bits` layers, Q5_K elsewhere."""
        dtypes = plan_dtypes_by_module("q5_k_m", BASE_SHAPE)
        more_bits_layers = {index for index in range(16) if use_more_bits(index, 16)}
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q6_k) == more_bits_layers
        assert self._layers_with(dtypes, "down_proj", Dtype.gguf_q6_k) == more_bits_layers
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q5_k) == set(range(16)) - more_bits_layers

    def test_q5_0_ffn_down_with_imatrix_uses_q5_1(self):
        """The first eighth of ffn_down layers of q5_0 is Q5_1 when an imatrix is used, as for q4_0 and Q4_1."""
        with_imatrix = plan_dtypes_by_module("q5_0", BASE_SHAPE, has_imatrix=True)
        without_imatrix = plan_dtypes_by_module("q5_0", BASE_SHAPE, has_imatrix=False)
        assert self._layers_with(with_imatrix, "down_proj", Dtype.gguf_q5_1) == {0, 1}
        assert self._layers_with(without_imatrix, "down_proj", Dtype.gguf_q5_0) == set(range(16))

    @pytest.mark.parametrize("recipe", ["q5_k_s", "q5_1", "q6_k", "q8_0"])
    def test_uniform_recipes_only_change_the_output(self, recipe: str):
        """
        q5_k_s, q5_1, q6_k and q8_0: every tensor keeps the base type, except the output (Q6_K, Q8_0 for q8_0).

        :param str recipe: Recipe name.
        """
        plan = build_gguf_recipe_plan(recipe, BASE_SHAPE)
        expected_output_dtype = Dtype.gguf_q8_0 if recipe == "q8_0" else Dtype.gguf_q6_k
        expected_layer_dtypes = {"*embed_tokens": plan.base_dtype}
        if expected_output_dtype != plan.base_dtype:
            expected_layer_dtypes["lm_head"] = expected_output_dtype
        assert plan.layer_dtypes == expected_layer_dtypes

    def test_q4_k_s_attention_value_and_ffn_down(self):
        """q4_k_s: attn_v is Q5_K for the first 4 layers, ffn_down is Q5_K for the first eighth of the layers."""
        dtypes = plan_dtypes_by_module("q4_k_s", BASE_SHAPE)
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q5_k) == {0, 1, 2, 3}
        assert self._layers_with(dtypes, "down_proj", Dtype.gguf_q5_k) == {0, 1}
        assert self._layers_with(dtypes, "v_proj", Dtype.gguf_q4_k) == set(range(4, 16))
        assert self._layers_with(dtypes, "down_proj", Dtype.gguf_q4_k) == set(range(2, 16))

    @pytest.mark.parametrize("recipe", ["q4_0", "q4_1"])
    def test_attention_value_stays_on_base_for_legacy_recipes(self, recipe: str):
        """q4_0 / q4_1: attn_v is never promoted."""
        dtypes = plan_dtypes_by_module(recipe, BASE_SHAPE)
        base_dtype = build_gguf_recipe_plan(recipe, BASE_SHAPE).base_dtype
        assert self._layers_with(dtypes, "v_proj", base_dtype) == set(range(16))

    @pytest.mark.parametrize("recipe", ["iq4_nl", "iq4_xs"])
    def test_iq4_attention_value_depends_on_grouped_query_attention(self, recipe: str):
        """
        iq4_nl / iq4_xs: attn_v is Q5_K on every layer when at least 4 query heads share a key/value head
        (``n_gqa() >= 4``), and stays on the base type otherwise.

        :param str recipe: Recipe name.
        """
        base_dtype = build_gguf_recipe_plan(recipe, BASE_SHAPE).base_dtype
        grouped = plan_dtypes_by_module(recipe, replace(BASE_SHAPE, num_key_value_heads=2))
        assert self._layers_with(grouped, "v_proj", Dtype.gguf_q5_k) == set(range(16))
        # 8 heads over 3 key/value heads: `n_gqa()` rounds 2.67 down to 2.
        not_grouped_enough = plan_dtypes_by_module(recipe, replace(BASE_SHAPE, num_key_value_heads=3))
        assert self._layers_with(not_grouped_enough, "v_proj", base_dtype) == set(range(16))

    @pytest.mark.parametrize("recipe", ["iq4_nl", "iq4_xs"])
    def test_iq4_ffn_down_without_imatrix_uses_q5_k(self, recipe: str):
        """
        iq4_nl / iq4_xs: the first eighth of ffn_down layers is Q5_K without an imatrix, the base type with one.

        :param str recipe: Recipe name.
        """
        base_dtype = build_gguf_recipe_plan(recipe, BASE_SHAPE).base_dtype
        without_imatrix = plan_dtypes_by_module(recipe, BASE_SHAPE, has_imatrix=False)
        with_imatrix = plan_dtypes_by_module(recipe, BASE_SHAPE, has_imatrix=True)
        assert self._layers_with(without_imatrix, "down_proj", Dtype.gguf_q5_k) == {0, 1}
        assert self._layers_with(without_imatrix, "down_proj", base_dtype) == set(range(2, 16))
        assert self._layers_with(with_imatrix, "down_proj", base_dtype) == set(range(16))

    def test_iq4_xs_falls_back_to_iq4_nl(self):
        """iq4_xs on widths divisible by 32 but not by 256: the IQ4_XS tensors become IQ4_NL, the output Q8_0."""
        shape = replace(BASE_SHAPE, hidden_size=288, num_attention_heads=9, num_key_value_heads=3, head_dim=32)
        plan = build_gguf_recipe_plan("iq4_xs", shape)
        assert plan.layer_dtypes["*.self_attn.q_proj"] == Dtype.gguf_iq4_nl
        assert plan.layer_dtypes["lm_head"] == Dtype.gguf_q8_0

    def test_iq4_nl_output_falls_back_from_q6_k_to_q8_0(self):
        """iq4_nl selects Q6_K for the output (its own block size of 32 divides the width), which falls back to Q8_0."""
        shape = replace(BASE_SHAPE, hidden_size=288, num_attention_heads=9, num_key_value_heads=3, head_dim=32)
        plan = build_gguf_recipe_plan("iq4_nl", shape)
        assert plan.layer_dtypes["lm_head"] == Dtype.gguf_q8_0
        assert "*.self_attn.q_proj" not in plan.layer_dtypes

    def test_q4_0_ffn_down_with_imatrix_uses_q4_1(self):
        """The first eighth of ffn_down layers of q4_0 is Q4_1 when an imatrix is used (not covered by snapshots)."""
        with_imatrix = plan_dtypes_by_module("q4_0", BASE_SHAPE, has_imatrix=True)
        without_imatrix = plan_dtypes_by_module("q4_0", BASE_SHAPE, has_imatrix=False)
        assert self._layers_with(with_imatrix, "down_proj", Dtype.gguf_q4_1) == {0, 1}
        assert self._layers_with(with_imatrix, "down_proj", Dtype.gguf_q4_0) == set(range(2, 16))
        assert self._layers_with(without_imatrix, "down_proj", Dtype.gguf_q4_0) == set(range(16))

    @pytest.mark.parametrize("recipe", ["q4_k_m", "q4_k_s", "q4_1"])
    def test_imatrix_only_affects_q4_0(self, recipe: str):
        assert plan_dtypes_by_module(recipe, BASE_SHAPE, has_imatrix=True) == plan_dtypes_by_module(
            recipe, BASE_SHAPE, has_imatrix=False
        )

    @pytest.mark.parametrize(
        ("recipe", "expected_output_dtype"),
        [
            ("q4_k_m", Dtype.gguf_q6_k),
            ("q4_k_s", Dtype.gguf_q6_k),
            ("q4_0", Dtype.gguf_q6_k),
            ("q4_1", Dtype.gguf_q6_k),
            ("iq4_nl", Dtype.gguf_q6_k),
            ("iq4_xs", Dtype.gguf_q6_k),
            ("q5_k_m", Dtype.gguf_q6_k),
            ("q5_0", Dtype.gguf_q6_k),
        ],
    )
    def test_untied_output_and_embedding(self, recipe: str, expected_output_dtype: Dtype):
        """Untied: lm_head is Q6_K, the embedding keeps the base type and is still listed explicitly."""
        plan = build_gguf_recipe_plan(recipe, BASE_SHAPE)
        assert plan.layer_dtypes["lm_head"] == expected_output_dtype
        assert plan.layer_dtypes["*embed_tokens"] == plan.base_dtype

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_tied_embedding_follows_output_type(self, recipe: str):
        """Tied: the embedding is quantized like the output tensor, and so is the output projection that shares its
        weight (nothing is excluded)."""
        plan = build_gguf_recipe_plan(recipe, replace(BASE_SHAPE, tie_word_embeddings=True))
        expected_dtype = Dtype.gguf_q8_0 if recipe == "q8_0" else Dtype.gguf_q6_k
        assert plan.layer_dtypes["*embed_tokens"] == expected_dtype
        assert plan.layer_dtypes["lm_head"] == expected_dtype
        assert plan.exclude == []

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    def test_embedding_always_listed(self, recipe: str):
        plan = build_gguf_recipe_plan(recipe, BASE_SHAPE)
        assert "*embed_tokens" in plan.layer_dtypes

    def test_layer_dtypes_contain_only_overrides(self):
        """Apart from the embedding, no entry equals the base dtype."""
        plan = build_gguf_recipe_plan("q4_k_m", BASE_SHAPE)
        for pattern, dtype in plan.layer_dtypes.items():
            if pattern != "*embed_tokens":
                assert dtype != plan.base_dtype, pattern

    def test_patterns_use_explicit_layer_indices(self):
        plan = build_gguf_recipe_plan("q4_k_m", BASE_SHAPE)
        assert "*.layers.0.self_attn.v_proj" in plan.layer_dtypes
        assert "*.layers.0.mlp.down_proj" in plan.layer_dtypes
        assert "lm_head" in plan.layer_dtypes

    def test_output_falls_back_to_q8_0_when_hidden_size_not_block_multiple(self):
        """`output` is Q8_0 when n_embd is not divisible by the block size of the base type."""
        shape = replace(BASE_SHAPE, hidden_size=288, num_attention_heads=9, num_key_value_heads=3, head_dim=32)
        plan = build_gguf_recipe_plan("q4_k_m", shape)
        # 288 % 256 != 0, so Q8_0 (block size 32) is selected directly.
        assert plan.layer_dtypes["lm_head"] == Dtype.gguf_q8_0
        # q/k/gate/up in the same model hit the fallback Q4_K -> Q5_0.
        assert plan.layer_dtypes["*.self_attn.q_proj"] == Dtype.gguf_q5_0

    def test_fallback_applies_to_ffn_down(self):
        """intermediate_size not divisible by 256 turns Q4_K / Q5_K / Q6_K ffn_down into Q5_0 / Q5_1 / Q8_0."""
        shape = replace(BASE_SHAPE, intermediate_size=5504)  # 5504 = 172 * 32 = 21.5 * 256
        medium = build_gguf_recipe_plan("q4_k_m", shape)
        assert medium.layer_dtypes["*.layers.0.mlp.down_proj"] == Dtype.gguf_q8_0  # Q6_K -> Q8_0
        assert medium.layer_dtypes["*.layers.2.mlp.down_proj"] == Dtype.gguf_q5_0  # Q4_K -> Q5_0
        small = build_gguf_recipe_plan("q4_k_s", shape)
        assert small.layer_dtypes["*.layers.0.mlp.down_proj"] == Dtype.gguf_q5_1  # Q5_K -> Q5_1
        assert small.layer_dtypes["*.layers.5.mlp.down_proj"] == Dtype.gguf_q5_0  # Q4_K -> Q5_0

    def test_attention_output_uses_heads_times_head_dim(self):
        """attn_output has num_attention_heads * head_dim columns, not hidden_size (e.g. Gemma3)."""
        # hidden_size is a multiple of 256, but 8 * 40 = 320 is not -> fallback.
        shape = replace(BASE_SHAPE, head_dim=40)
        plan = build_gguf_recipe_plan("q4_k_m", shape)
        assert plan.layer_dtypes["*.self_attn.o_proj"] == Dtype.gguf_q5_0
        # The reverse: hidden_size not a multiple of 256, but heads * head_dim is.
        shape = replace(BASE_SHAPE, hidden_size=320, head_dim=64)
        plan = build_gguf_recipe_plan("q4_k_m", shape)
        assert "*.self_attn.o_proj" not in plan.layer_dtypes
        assert plan.layer_dtypes["*.self_attn.q_proj"] == Dtype.gguf_q5_0


class TestLlama70B:
    SHAPE_70B = replace(
        BASE_SHAPE,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
    )

    def test_q4_k_attention_value_is_bumped_to_q5_k(self):
        """On a 70B Llama the attn_v tensors that would be Q4_K become Q5_K; Q6_K layers stay."""
        dtypes = plan_dtypes_by_module("q4_k_m", self.SHAPE_70B)
        for layer_index in range(80):
            expected = Dtype.gguf_q6_k if use_more_bits(layer_index, 80) else Dtype.gguf_q5_k
            assert dtypes[f"model.layers.{layer_index}.self_attn.v_proj"] == expected

    def test_q4_k_s_attention_value_is_q5_k_everywhere(self):
        dtypes = plan_dtypes_by_module("q4_k_s", self.SHAPE_70B)
        for layer_index in range(80):
            assert dtypes[f"model.layers.{layer_index}.self_attn.v_proj"] == Dtype.gguf_q5_k

    def test_q4_0_is_not_bumped(self):
        dtypes = plan_dtypes_by_module("q4_0", self.SHAPE_70B)
        assert {dtypes[f"model.layers.{index}.self_attn.v_proj"] for index in range(80)} == {Dtype.gguf_q4_0}

    @pytest.mark.parametrize(
        "shape",
        [
            replace(SHAPE_70B, num_key_value_heads=64),  # 65B: multi-head attention
            replace(SHAPE_70B, num_hidden_layers=79),
            replace(SHAPE_70B, model_type="gemma3"),
        ],
        ids=["mha-65b", "79-layers", "other-arch"],
    )
    def test_not_applied_outside_70b(self, shape: GgufModelShape):
        dtypes = plan_dtypes_by_module("q4_k_s", shape)
        assert dtypes[f"model.layers.{shape.num_hidden_layers - 1}.self_attn.v_proj"] == Dtype.gguf_q4_k

    @pytest.mark.parametrize("model_type", ["qwen2", "olmo"])
    def test_applied_to_other_80_layer_architectures(self, model_type: str):
        shape = replace(self.SHAPE_70B, model_type=model_type, num_key_value_heads=64)
        dtypes = plan_dtypes_by_module("q4_k_s", shape)
        assert dtypes["model.layers.79.self_attn.v_proj"] == Dtype.gguf_q5_k

    def test_not_applied_to_mistral(self):
        """Mistral is a separate architecture in llama.cpp whose loader never assigns LLM_TYPE_70B."""
        dtypes = plan_dtypes_by_module("q4_k_s", replace(self.SHAPE_70B, model_type="mistral"))
        assert dtypes["model.layers.79.self_attn.v_proj"] == Dtype.gguf_q4_k

    @pytest.mark.parametrize(("model_type", "num_hidden_layers"), [("deci", 80), ("jais2", 68)])
    def test_unimplemented_70b_architectures_are_rejected(self, model_type: str, num_hidden_layers: int):
        """These loaders also set LLM_TYPE_70B, so silently skipping the bump would disagree with llama.cpp."""
        shape = replace(self.SHAPE_70B, model_type=model_type, num_hidden_layers=num_hidden_layers)
        with pytest.raises(NotImplementedError, match="LLM_TYPE_70B"):
            build_gguf_recipe_plan("q4_k_s", shape)

    @pytest.mark.parametrize(("model_type", "num_hidden_layers"), [("deci", 40), ("jais2", 40)])
    def test_those_architectures_are_accepted_at_other_layer_counts(self, model_type: str, num_hidden_layers: int):
        shape = replace(self.SHAPE_70B, model_type=model_type, num_hidden_layers=num_hidden_layers)
        dtypes = plan_dtypes_by_module("q4_k_s", shape)
        assert dtypes[f"model.layers.{num_hidden_layers - 1}.self_attn.v_proj"] == Dtype.gguf_q4_k


class TestTensorTypeFallback:
    @pytest.mark.parametrize(
        ("target_dtype", "num_columns", "expected_dtype"),
        [
            (Dtype.gguf_q4_k, 5504, Dtype.gguf_q5_0),
            (Dtype.gguf_q5_k, 5504, Dtype.gguf_q5_1),
            (Dtype.gguf_q6_k, 5504, Dtype.gguf_q8_0),
            (Dtype.gguf_iq4_xs, 5504, Dtype.gguf_iq4_nl),
            (Dtype.gguf_iq2_xxs, 5504, Dtype.gguf_iq4_nl),
            (Dtype.gguf_iq2_xs, 5504, Dtype.gguf_iq4_nl),
            (Dtype.gguf_iq2_s, 5504, Dtype.gguf_iq4_nl),
            (Dtype.gguf_q2_0, 5536, Dtype.gguf_q4_0),
            (Dtype.gguf_q2_0_imatrix, 5536, Dtype.gguf_q4_0),
        ],
    )
    def test_fallback_table(self, target_dtype: Dtype, num_columns: int, expected_dtype: Dtype):
        """
        Verify each fallback mapping of llama.cpp for a width divisible by 32 but not by 256.

        :param Dtype target_dtype: Type selected by the recipe.
        :param int num_columns: Row width of the tensor.
        :param Dtype expected_dtype: Type llama.cpp falls back to.
        """
        assert tensor_type_fallback("w", num_columns, target_dtype) == expected_dtype

    @pytest.mark.parametrize("target_dtype", [Dtype.gguf_q4_k, Dtype.gguf_q5_k, Dtype.gguf_q6_k, Dtype.gguf_iq4_xs])
    def test_no_fallback_when_divisible(self, target_dtype: Dtype):
        assert tensor_type_fallback("w", 1024, target_dtype) == target_dtype

    @pytest.mark.parametrize("target_dtype", [Dtype.gguf_q4_0, Dtype.gguf_q4_1, Dtype.gguf_q5_0, Dtype.gguf_q8_0])
    def test_block_size_of_target_is_used_not_256(self, target_dtype: Dtype):
        """A 32-block type with a width of 64 columns needs no fallback although 64 % 256 != 0."""
        assert tensor_type_fallback("w", 64, target_dtype) == target_dtype

    @pytest.mark.parametrize(
        ("target_dtype", "fallback_name"),
        [
            (Dtype.gguf_q4_k, "gguf_q5_0"),
            (Dtype.gguf_q5_k, "gguf_q5_1"),
            (Dtype.gguf_q6_k, "gguf_q8_0"),
            (Dtype.gguf_iq4_xs, "gguf_iq4_nl"),
            (Dtype.gguf_q4_0, "gguf_q4_0"),
        ],
    )
    def test_still_not_divisible_raises(self, target_dtype: Dtype, fallback_name: str):
        """llama.cpp would use F16 here; Quark must raise and name the tensor and both types."""
        with pytest.raises(ValueError) as exception_info:
            tensor_type_fallback("model.layers.0.mlp.down_proj", 5500, target_dtype)
        message = str(exception_info.value)
        assert "model.layers.0.mlp.down_proj" in message
        assert target_dtype.value in message
        assert fallback_name in message

    def test_plan_raises_on_unusual_shape(self):
        shape = replace(BASE_SHAPE, intermediate_size=5500)
        with pytest.raises(ValueError, match="down_proj"):
            build_gguf_recipe_plan("q4_k_m", shape)


class TestUnsupported:
    def test_unknown_recipe(self):
        with pytest.raises(ValueError) as exception_info:
            build_gguf_recipe_plan("q2_k", BASE_SHAPE)
        message = str(exception_info.value)
        for recipe in ALL_RECIPES:
            assert recipe in message

    @pytest.mark.parametrize(
        ("shape", "rule_text"),
        [
            pytest.param(replace(BASE_SHAPE, model_type="falcon"), "LLM_ARCH_FALCON", id="falcon"),
            pytest.param(replace(BASE_SHAPE, num_experts=8), "n_expert", id="moe"),
            pytest.param(replace(BASE_SHAPE, model_type="glm5_next"), "LLM_ARCH_GLM5_NEXT", id="glm5_next"),
            pytest.param(replace(BASE_SHAPE, model_type="muse_spark"), "LLM_ARCH_MUSE_SPARK", id="muse_spark"),
            pytest.param(replace(BASE_SHAPE, model_type="bailingmoe3"), "LLM_ARCH_BAILINGMOE3", id="bailingmoe3"),
        ],
    )
    @pytest.mark.parametrize("recipe", ["q4_k_m", "q4_0"])
    def test_architecture_rejection(self, shape: GgufModelShape, rule_text: str, recipe: str):
        """
        Verify that architectures with unimplemented llama.cpp rules are rejected and the message points to the
        llama.cpp rule and to the manual `layer_quant_config` alternative.

        :param GgufModelShape shape: Shape of the rejected architecture.
        :param str rule_text: Text naming the llama.cpp rule that must appear in the message.
        :param str recipe: Recipe name.
        """
        with pytest.raises(NotImplementedError) as exception_info:
            build_gguf_recipe_plan(recipe, shape)
        message = str(exception_info.value)
        assert rule_text in message
        assert "layer_quant_config" in message


class TestFromModelConfig:
    CONFIG_DICT = {
        "model_type": "llama",
        "hidden_size": 512,
        "intermediate_size": 1536,
        "num_hidden_layers": 16,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 64,
        "tie_word_embeddings": False,
    }

    def test_dict(self):
        assert GgufModelShape.from_model_config(self.CONFIG_DICT) == BASE_SHAPE

    def test_pretrained_config(self):
        config = LlamaConfig(**{key: value for key, value in self.CONFIG_DICT.items() if key != "model_type"})
        assert GgufModelShape.from_model_config(config) == BASE_SHAPE

    def test_module_with_config(self):
        class ModuleWithConfig(nn.Module):
            def __init__(self, config: "transformers.LlamaConfig"):
                super().__init__()
                self.config = config

        config = LlamaConfig(**{key: value for key, value in self.CONFIG_DICT.items() if key != "model_type"})
        assert GgufModelShape.from_model_config(ModuleWithConfig(config)) == BASE_SHAPE

    def test_defaults(self):
        """head_dim defaults to hidden_size // heads, kv heads to heads, tie_word_embeddings to False."""
        minimal_config = {
            "model_type": "llama",
            "hidden_size": 512,
            "intermediate_size": 1536,
            "num_hidden_layers": 16,
            "num_attention_heads": 8,
        }
        shape = GgufModelShape.from_model_config(minimal_config)
        assert shape.head_dim == 64
        assert shape.num_key_value_heads == 8
        assert shape.tie_word_embeddings is False
        assert shape.num_experts == 1

    def test_text_config_is_flattened(self):
        """Multimodal configs keep the decoder hyperparameters in `text_config`."""
        nested_config = {
            "model_type": "gemma3",
            "tie_word_embeddings": True,
            "text_config": {
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_hidden_layers": 34,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
            },
        }
        shape = GgufModelShape.from_model_config(nested_config)
        assert shape.hidden_size == 2560
        assert shape.head_dim == 256
        assert shape.model_type == "gemma3"

    def test_text_config_object_is_flattened(self):
        """A ``text_config`` given as a config object rather than a dictionary is flattened the same way."""
        text_config = LlamaConfig(**{key: value for key, value in self.CONFIG_DICT.items() if key != "model_type"})
        shape = GgufModelShape.from_model_config({"model_type": "llama", "text_config": text_config})
        assert replace(shape, tie_word_embeddings=False) == BASE_SHAPE

    @pytest.mark.parametrize("expert_key", ["num_experts", "num_local_experts", "n_routed_experts"])
    def test_expert_count_keys(self, expert_key: str):
        shape = GgufModelShape.from_model_config({**self.CONFIG_DICT, expert_key: 8})
        assert shape.num_experts == 8

    @pytest.mark.parametrize(
        "missing_key", ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads"]
    )
    def test_missing_required_hyperparameter(self, missing_key: str):
        config = {key: value for key, value in self.CONFIG_DICT.items() if key != missing_key}
        with pytest.raises(ValueError, match=missing_key):
            GgufModelShape.from_model_config(config)

    def test_unsupported_input_type(self):
        with pytest.raises(ValueError, match="Unsupported model config"):
            GgufModelShape.from_model_config(42)


class TestTemplateIntegration:
    """``LLMTemplate.get_gguf_recipe_config`` turns a plan into a Quark ``QConfig``."""

    CONFIG = LlamaConfig(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        num_key_value_heads=4,
        vocab_size=256,
        tie_word_embeddings=False,
        architectures=["LlamaForCausalLM"],
    )

    @staticmethod
    def template() -> LLMTemplate:
        return LLMTemplate.get("llama")

    def test_supported_recipes(self):
        assert LLMTemplate.get_supported_gguf_recipes() == [*ALL_RECIPES]
        # The returned list must not be the class attribute itself, mutating it would corrupt the template.
        LLMTemplate.get_supported_gguf_recipes().append("q2_k")
        assert "q2_k" not in LLMTemplate.get_supported_gguf_recipes()

    def test_config_dtypes_follow_the_plan(self):
        config = self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG)
        plan = build_gguf_recipe_plan("q4_k_m", GgufModelShape.from_model_config(self.CONFIG))

        assert config.global_quant_config.weight.dtype == plan.base_dtype
        assert set(config.layer_quant_config) == set(plan.layer_dtypes)
        for pattern, dtype in plan.layer_dtypes.items():
            assert config.layer_quant_config[pattern].weight.dtype == dtype
        # Weight-only: llama.cpp quantizes no activation.
        assert config.global_quant_config.input_tensors is None

    def test_output_projection_is_not_excluded(self):
        """The template default excludes `lm_head`, but the recipe gives it a type of its own."""
        assert "lm_head" in self.template().exclude_layers_name
        config = self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG)
        assert config.exclude == []
        assert config.layer_quant_config["lm_head"].weight.dtype == Dtype.gguf_q6_k

    def test_tied_output_projection_takes_the_embedding_type(self):
        """A tied `lm_head` shares the embedding weight: it is quantized to the format of the embedding, so that it
        computes with the encode that the GGUF file holds as `token_embd.weight`."""
        config = self.template().get_gguf_recipe_config("q4_k_m", replace_config(self.CONFIG, tie_word_embeddings=True))
        assert config.exclude == []
        assert config.layer_quant_config["*embed_tokens"].weight.dtype == Dtype.gguf_q6_k
        assert config.layer_quant_config["lm_head"].weight.dtype == Dtype.gguf_q6_k

    def test_embedding_is_always_configured(self):
        """`nn.Embedding` is matched strictly in Quark, so it never inherits the global config."""
        config = self.template().get_gguf_recipe_config("q4_0", self.CONFIG)
        assert config.layer_quant_config["*embed_tokens"].weight.dtype == Dtype.gguf_q4_0

    @pytest.mark.parametrize("tie_word_embeddings", [True, False], ids=["tied", "untied"])
    def test_template_exclusions_are_kept(self, tie_word_embeddings: bool):
        """
        The template's own exclusions (the vision tower of ``gemma3``) stay excluded, except the output projection,
        which the recipe gives a type of its own (the embedding's, when tied).

        :param bool tie_word_embeddings: Whether the output projection is tied to the embedding.
        """
        template = LLMTemplate.get("gemma3")
        assert "*lm_head" in template.exclude_layers_name
        config = template.get_gguf_recipe_config(
            "q4_k_m", replace_config(self.CONFIG, tie_word_embeddings=tie_word_embeddings)
        )
        assert config.exclude == ["*vision_tower*", "*multi_modal_projector*"]
        assert "lm_head" in config.layer_quant_config

    def test_template_exclusions_need_not_match_the_model(self):
        """The template's exclusions cover every variant of its model type, e.g. a checkpoint without a vision tower."""
        model = LlamaForCausalLM(self.CONFIG)
        config = LLMTemplate.get("gemma3").get_gguf_recipe_config("q4_k_m", self.CONFIG, model=model)
        assert config.exclude == ["*vision_tower*", "*multi_modal_projector*"]

    def test_explicit_exclude_layers_win(self):
        config = self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, exclude_layers=["lm_head"])
        assert config.exclude == ["lm_head"]

    def test_has_imatrix_is_forwarded(self):
        """`has_imatrix` reaches the plan: `q4_0` uses Q4_1 on the first ffn_down layers only with an imatrix."""
        with_imatrix = self.template().get_gguf_recipe_config("q4_0", self.CONFIG, has_imatrix=True)
        without_imatrix = self.template().get_gguf_recipe_config("q4_0", self.CONFIG, has_imatrix=False)
        assert with_imatrix.layer_quant_config["*.layers.0.mlp.down_proj"].weight.dtype == Dtype.gguf_q4_1
        assert "*.layers.0.mlp.down_proj" not in without_imatrix.layer_quant_config

    def test_algorithm_is_forwarded(self):
        config = self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, algorithm="awq")
        assert config.algo_config is not None and len(config.algo_config) == 1

    @pytest.mark.parametrize("reserved_parameter", ["scheme", "layer_config"])
    def test_recipe_controlled_parameters_cannot_be_overridden(self, reserved_parameter: str):
        with pytest.raises(ValueError, match=reserved_parameter):
            self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, **{reserved_parameter: "fp8"})

    @pytest.mark.parametrize("unsupported_parameter", ["kv_cache_scheme", "attention_scheme"])
    def test_kv_cache_and_attention_schemes_are_rejected(self, unsupported_parameter: str):
        """
        ``kv_cache_scheme`` and ``attention_scheme`` would add ``*k_proj``, ``*v_proj`` and ``*q_proj`` patterns that
        replace the per-layer GGUF types of the recipe, and a GGUF file cannot store them: they are rejected.

        :param str unsupported_parameter: Parameter of ``get_config`` that a recipe does not support.
        """
        with pytest.raises(ValueError, match=f"`{unsupported_parameter}` cannot be combined with a GGUF recipe"):
            self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, **{unsupported_parameter: "fp8"})

    def test_unknown_recipe(self):
        with pytest.raises(ValueError, match="Unsupported GGUF recipe"):
            self.template().get_gguf_recipe_config("q2_k_m", self.CONFIG)

    def test_recipe_is_rejected_as_a_scheme(self):
        """`get_config` must not silently fall through to "unsupported scheme" for a recipe name."""
        with pytest.raises(ValueError, match="get_gguf_recipe_config"):
            self.template().get_config(scheme="q4_k_m")

    def test_patterns_are_checked_against_the_model(self):
        model = LlamaForCausalLM(self.CONFIG)
        # Does not raise: the default patterns follow the Llama naming convention.
        self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, model=model)

        renamed = GgufTensorNames(ffn_down="mlp.down")
        with pytest.raises(ValueError, match="match no quantizable module"):
            self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, model=model, tensor_names=renamed)

    def test_tied_exclusion_is_checked_against_the_model(self):
        """The `lm_head` pattern of a tied model is checked like the others, a typo in it must not pass silently."""
        config = replace_config(self.CONFIG, tie_word_embeddings=True)
        model = LlamaForCausalLM(config)
        with pytest.raises(ValueError, match="lm_head_typo"):
            self.template().get_gguf_recipe_config(
                "q4_k_m", config, model=model, tensor_names=GgufTensorNames(output="lm_head_typo")
            )

    def test_every_module_of_a_real_model_is_covered(self):
        """No linear or embedding may fall through to the global config by accident."""
        model = LlamaForCausalLM(self.CONFIG)
        config = self.template().get_gguf_recipe_config("q4_k_m", self.CONFIG, model=model)
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear | nn.Embedding):
                continue
            matches = [pattern for pattern in config.layer_quant_config if fnmatch.fnmatch(name, pattern)]
            assert len(matches) <= 1, f"Patterns {matches} overlap on {name}"
            if isinstance(module, nn.Embedding):
                assert matches, f"{name} is an embedding and would not be quantized without an explicit pattern"


def replace_config(config: "transformers.LlamaConfig", **overrides: object) -> "transformers.LlamaConfig":
    return LlamaConfig(**{**config.to_dict(), **overrides})


def test_mixed_gguf_formats_through_the_template() -> None:
    """
    Verify that one model can mix GGUF formats per layer through ``LLMTemplate``, as llama.cpp's composite types do
    (e.g. ``Q4_K_M`` keeps ``Q4_K`` as the base type and raises ``attn_v`` / ``ffn_down`` to ``Q6_K``): every layer
    gets the format of its pattern, ``lm_head`` stays excluded, and each weight quantizer equals the reference kernel.
    This covers the per-layer mixing only, not llama.cpp's rules choosing the format of each layer.
    """
    # Restore the CPU random state, which the seeding below changes. The model stays on CPU, so no other device is forked.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model_config = LlamaConfig(
            vocab_size=64,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = LlamaForCausalLM(model_config).eval()
        # An explicit `exclude_layers`: the template shares its default list with the configs it builds, which other
        # tests may extend.
        config = LLMTemplate.get("llama").get_config(
            scheme="gguf_q4_k",
            layer_config={"*v_proj": "gguf_q6_k", "*down_proj": "gguf_q6_k"},
            exclude_layers=["lm_head"],
        )
        calibration_data = [torch.randint(0, model_config.vocab_size, (1, 16)) for _ in range(2)]
        model = ModelQuantizer(config).quantize_model(model, calibration_data)

    expected_dtypes = {
        "self_attn.q_proj": Dtype.gguf_q4_k,
        "self_attn.k_proj": Dtype.gguf_q4_k,
        "self_attn.v_proj": Dtype.gguf_q6_k,
        "self_attn.o_proj": Dtype.gguf_q4_k,
        "mlp.gate_proj": Dtype.gguf_q4_k,
        "mlp.up_proj": Dtype.gguf_q4_k,
        "mlp.down_proj": Dtype.gguf_q6_k,
    }
    for layer_index in range(model_config.num_hidden_layers):
        for module_name, expected_dtype in expected_dtypes.items():
            module = model.get_submodule(f"model.layers.{layer_index}.{module_name}")
            weight_quantizer = module._weight_quantizer
            assert isinstance(weight_quantizer, NonScaledFakeQuantize)
            assert weight_quantizer.dtype == expected_dtype
            fmt = get_gguf_format(expected_dtype.value.removeprefix("gguf_"))
            weight = module.weight.data
            expected = fmt.dequantize(fmt.quantize(weight)).reshape(weight.shape)
            torch.testing.assert_close(weight_quantizer(weight), expected, rtol=0, atol=0)
    assert not hasattr(model.lm_head, "_weight_quantizer")
    with torch.no_grad():
        assert torch.isfinite(model(calibration_data[0]).logits).all()


# Two layers are enough to end-to-end test the plan: ``use_more_bits`` gives the first layer the base format and the last
# one the raised format. The encoders run on the CPU in these tests, so every extra layer costs CI time.
END_TO_END_NUM_HIDDEN_LAYERS = 2


class TestEndToEndQuantization:
    """Quantize a small Llama with each recipe and check the GGUF format of every weight quantizer."""

    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    @pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
    def test_quantized_formats_follow_the_plan(self, recipe: str, tie_word_embeddings: bool):
        """
        Verify that ``quantize_model`` gives every linear and embedding the GGUF format of the plan, and the tied output
        projection the format of the embedding it shares its weight with, and that the quantized model runs.

        :param str recipe: Recipe name.
        :param bool tie_word_embeddings: Whether the output projection shares the embedding weight.
        """
        # Restore the CPU random state, which the seeding below changes. The model stays on CPU, so no other device is
        # forked.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model_config = replace_config(
                TestTemplateIntegration.CONFIG,
                tie_word_embeddings=tie_word_embeddings,
                num_hidden_layers=END_TO_END_NUM_HIDDEN_LAYERS,
            )
            model = LlamaForCausalLM(model_config).eval()
            quantization_config = LLMTemplate.get("llama").get_gguf_recipe_config(recipe, model_config, model=model)
            calibration_data = [torch.randint(0, model_config.vocab_size, (1, 8))]
            model = ModelQuantizer(quantization_config).quantize_model(model, calibration_data)

        shape = GgufModelShape.from_model_config(model_config)
        plan = build_gguf_recipe_plan(recipe, shape)
        for module_name in module_names_of_shape(shape):
            weight_quantizer = model.get_submodule(module_name)._weight_quantizer
            assert isinstance(weight_quantizer, NonScaledFakeQuantize), module_name
            assert weight_quantizer.dtype == resolve_dtype(module_name, plan.base_dtype, plan.layer_dtypes)
        if tie_word_embeddings:
            assert model.lm_head.weight is model.model.embed_tokens.weight
            assert model.lm_head._weight_quantizer.dtype == model.model.embed_tokens._weight_quantizer.dtype
        with torch.no_grad():
            assert torch.isfinite(model(calibration_data[0]).logits).all()

    @pytest.mark.skipif(not is_gguf_available_and_minimum_version(), reason="gguf is not installed")
    @pytest.mark.parametrize("recipe", ALL_RECIPES)
    @pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
    def test_exported_tensor_types_follow_the_plan(self, recipe: str, tie_word_embeddings: bool, tmp_path: Path):
        """
        Verify that ``export_gguf`` writes every quantized tensor with the GGML type of the plan, as ``llama-quantize``
        does, and writes ``output.weight`` only when the embeddings are untied.

        :param str recipe: Recipe name.
        :param bool tie_word_embeddings: Whether the output projection shares the embedding weight.
        :param pathlib.Path tmp_path: Directory the GGUF file is exported to.
        """
        # Restore the CPU random state, which the seeding below changes. The model stays on CPU, so no other device is
        # forked: forking every CUDA device is slow and does not change the outcome.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model_config = replace_config(
                TestTemplateIntegration.CONFIG,
                tie_word_embeddings=tie_word_embeddings,
                num_hidden_layers=END_TO_END_NUM_HIDDEN_LAYERS,
            )
            model = LlamaForCausalLM(model_config).eval()
            quantization_config = LLMTemplate.get("llama").get_gguf_recipe_config(recipe, model_config, model=model)
            calibration_data = [torch.randint(0, model_config.vocab_size, (1, 8))]
            model = ModelQuantizer(quantization_config).quantize_model(model, calibration_data)

        shape = GgufModelShape.from_model_config(model_config)
        plan = build_gguf_recipe_plan(recipe, shape)
        # No tokenizer is available in this test, so the vocabulary is not written (as in test_gguf_iq2_gguf_export.py).
        with (
            patch.object(LlamaModelWriter, "set_vocab", lambda self: None),
            patch.object(LlamaModelWriter, "get_tensors", ModelWriter.get_tensors),
        ):
            export_gguf(model, output_dir=tmp_path, model_type="llama", tokenizer_path=tmp_path)
        reader = gguf.GGUFReader(str(tmp_path / "llama.gguf"))
        tensor_types = {tensor.name: tensor.tensor_type for tensor in reader.tensors}

        name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, shape.num_hidden_layers)
        for module_name in module_names_of_shape(shape):
            gguf_name = name_map.get_name(module_name)
            assert gguf_name is not None, module_name
            tensor_name = f"{gguf_name}.weight"
            assert tensor_name in tensor_types, tensor_name
            dtype = resolve_dtype(module_name, plan.base_dtype, plan.layer_dtypes)
            assert tensor_types[tensor_name] == GGUF_DTYPE_TO_GGML_TYPE[dtype], tensor_name

        if tie_word_embeddings:
            assert "output.weight" not in tensor_types
        else:
            assert "output.weight" in tensor_types

    @pytest.mark.skipif(not is_gguf_available_and_minimum_version(), reason="gguf is not installed")
    @pytest.mark.parametrize("recipe", ["q4_k_m", "q6_k", "q8_0"])
    @pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
    def test_logits_match_the_model_rebuilt_from_the_exported_file(
        self, recipe: str, tie_word_embeddings: bool, tmp_path: Path
    ):
        """
        Verify that the logits of the quantized PyTorch model equal those of a float model rebuilt from the exported
        GGUF file (every tensor decoded with ``gguf``'s own decoder, q/k un-permuted). With tied embeddings the file
        holds ``token_embd.weight`` only, as the embedding and as the output, so the output projection must compute
        with that same encode.

        :param str recipe: Recipe name.
        :param bool tie_word_embeddings: Whether the output projection shares the embedding weight.
        :param pathlib.Path tmp_path: Directory the GGUF file is exported to.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model_config = replace_config(
                TestTemplateIntegration.CONFIG,
                tie_word_embeddings=tie_word_embeddings,
                num_hidden_layers=END_TO_END_NUM_HIDDEN_LAYERS,
            )
            model = LlamaForCausalLM(model_config).eval()
            quantization_config = LLMTemplate.get("llama").get_gguf_recipe_config(recipe, model_config, model=model)
            calibration_data = [torch.randint(0, model_config.vocab_size, (1, 8))]
            model = ModelQuantizer(quantization_config).quantize_model(model, calibration_data)
            input_ids = torch.randint(0, model_config.vocab_size, (2, 16))
            with torch.no_grad():
                expected_logits = model(input_ids).logits
            rebuilt_model = LlamaForCausalLM(model_config).eval()

        with (
            patch.object(LlamaModelWriter, "set_vocab", lambda self: None),
            patch.object(LlamaModelWriter, "get_tensors", ModelWriter.get_tensors),
        ):
            export_gguf(model, output_dir=tmp_path, model_type="llama", tokenizer_path=tmp_path)
        tensors = {tensor.name: tensor for tensor in gguf.GGUFReader(str(tmp_path / "llama.gguf")).tensors}

        name_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, model_config.num_hidden_layers)
        num_heads = model_config.num_attention_heads
        num_key_value_heads = model_config.num_key_value_heads
        loaded_parameter_names = []
        with torch.no_grad():
            for parameter_name, parameter in rebuilt_model.named_parameters():
                gguf_name = name_map.get_name(parameter_name.removesuffix(".weight"))
                tensor = tensors.get(f"{gguf_name}.weight")
                assert tensor is not None, parameter_name
                decoded = torch.from_numpy(dequantize(tensor.data, tensor.tensor_type)).reshape(parameter.shape)
                if gguf_name.endswith(".attn_q"):
                    decoded = inverse_permute(decoded, num_heads, num_heads)
                if gguf_name.endswith(".attn_k"):
                    decoded = inverse_permute(decoded, num_heads, num_key_value_heads)
                parameter.copy_(decoded)
                loaded_parameter_names.append(parameter_name)
        # A tied lm_head is the embedding Parameter: it is rebuilt with it, from `token_embd.weight`.
        assert rebuilt_model.lm_head.weight is rebuilt_model.model.embed_tokens.weight or not tie_word_embeddings
        assert len(loaded_parameter_names) == len(list(model.named_parameters()))

        with torch.no_grad():
            rebuilt_logits = rebuilt_model(input_ids).logits
        torch.testing.assert_close(rebuilt_logits, expected_logits, rtol=1e-5, atol=1e-5)
