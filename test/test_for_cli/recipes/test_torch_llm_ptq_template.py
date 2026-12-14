#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The ``torch-llm-ptq`` recipes built with ``template_recipe`` (QUARK-1620).

Every such recipe is covered without a test of its own: each allowlist row builds a real Quark config
from the recipe's LLM template, and the template's model type is the only one the recipe accepts.
``test_recipes.py`` runs the checks every recipe shares; ``test_torch_llm_ptq_llama.py`` what is
particular to the first of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from recipe_kit import model_type_of

from quark.experimental.cli import api
from quark.experimental.cli.core.errors import UnsupportedError, ValidationError
from quark.experimental.cli.core.registry import PackageSource, RecipeRegistry
from quark.experimental.cli.shared.model_loaders import hf
from quark.experimental.cli.shared.quant_config import llm_template
from quark.experimental.cli.subcommands.torch_llm_ptq.template import TemplateParams

REGISTRY = RecipeRegistry([PackageSource()])
TEMPLATE_RECIPES = [
    REGISTRY.load("torch-llm-ptq", name)
    for name in REGISTRY.recipes("torch-llm-ptq")
    if issubclass(REGISTRY.load("torch-llm-ptq", name).recipe.params, TemplateParams)
]
ROWS = [(loaded, row) for loaded in TEMPLATE_RECIPES for row in loaded.recipe.support.rows]

DATA_FREE = {
    *("int4_wo_32", "int4_wo_64", "int4_wo_128", "int4_wo_per_channel", "int4_wa_64"),
    *("uint4_wo_32", "uint4_wo_64", "uint4_wo_128", "uint4_wo_per_channel", "ptpc_fp8", "mxfp4_weight_only"),
    *("mxfp4", "mxfp6_e3m2", "mxfp6_e2m3", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4_mxfp6_e2m3", "amdfp4", "amdfp4_g32"),
    "int4_fp8",
}
"""Schemes calibrated from the weights alone (dynamic activations, or none) when no algorithm is used.
mx6, mx9 and bfp16 are not: ModelQuantizer reads calibration data for them."""


def test_llama_is_a_template_recipe() -> None:
    assert "llama" in [loaded.recipe.name for loaded in TEMPLATE_RECIPES]


@pytest.mark.parametrize(
    "loaded,row", ROWS, ids=[f"{loaded.recipe.name}/{','.join(map(str, row.values()))}" for loaded, row in ROWS]
)
def test_every_supported_row_builds_a_quark_config(loaded: Any, row: dict[str, Any]) -> None:
    from quark.torch.quantization.config.config import QConfig

    template = model_type_of(loaded)
    config = llm_template.build_llm_config(template, row["quant_scheme"], row["algo"], row["kv_cache_dtype"])
    assert isinstance(config, QConfig)
    data_free = row["quant_scheme"] in DATA_FREE and row["algo"] is None and row["kv_cache_dtype"] is None
    assert llm_template.needs_calibration_data(config) is not data_free


@pytest.mark.parametrize("loaded", TEMPLATE_RECIPES, ids=[loaded.recipe.name for loaded in TEMPLATE_RECIPES])
def test_only_the_templates_model_type_is_accepted(
    loaded: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template, name = model_type_of(loaded), loaded.recipe.name
    assert name == template.replace("_", "-")
    row = loaded.recipe.support.rows[0]
    request = {"model_dir": "m", "output_dir": tmp_path / "o", "environment": "current", **row}
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: "not-" + template)
    with pytest.raises(UnsupportedError, match=f"'not-{template}' model; the {name} recipe quantizes '{template}'"):
        qcli.plan("torch-llm-ptq", name, **request)
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: template)
    assert qcli.plan("torch-llm-ptq", name, **request).recipe == name


def test_a_template_recipe_can_name_extras() -> None:
    from quark.experimental.cli.core.support_matrix import SupportMatrix
    from quark.experimental.cli.subcommands.torch_llm_ptq.llama.recipe import LlamaParams
    from quark.experimental.cli.subcommands.torch_llm_ptq.template import template_recipe

    rows = SupportMatrix.product(quant_scheme=["fp8"], algo=[None], kv_cache_dtype=[None])
    assert template_recipe("llama", LlamaParams, rows, extras=("vision",)).extras == ("vision",)


def test_the_offered_schemes_and_algorithms_are_quarks() -> None:
    """TemplateScheme and TemplateAlgorithm list what LLMTemplate takes, so no recipe lacks one."""
    from typing import get_args

    from quark.experimental.cli.subcommands.torch_llm_ptq.template import TemplateAlgorithm, TemplateScheme
    from quark.torch import LLMTemplate
    from quark.torch.quantization.config.template import get_supported_algorithm_types

    assert sorted(get_args(TemplateScheme)) == sorted(LLMTemplate.get_supported_schemes())
    assert sorted(get_args(TemplateAlgorithm)) == sorted(get_supported_algorithm_types())


def test_a_template_file_replaces_the_built_in_template_for_its_run_only(
    tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    import json

    from quark.torch import LLMTemplate

    built_in = LLMTemplate.get("llama")
    template = {"model_type": "llama", "kv_layers_name": ["*k_proj", "*v_proj"], "q_layer_name": "*q_proj"}
    (tmp_path / "llama.json").write_text(json.dumps(template), encoding="utf-8")
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    request = {"model_dir": "m", "output_dir": tmp_path / "o", "environment": "current", "quant_scheme": "fp8"}
    assert qcli.run(qcli.plan("torch-llm-ptq", "llama", template_file=tmp_path / "llama.json", **request)).ok
    used = fake_flow["config"][-1][0]
    assert used.model_type == "llama" and used is not built_in
    assert LLMTemplate.get("llama") is built_in  # not registered: a later run gets the built-in one
    assert qcli.run(qcli.plan("torch-llm-ptq", "llama", **request)).ok and fake_flow["config"][-1][0] == "llama"
    (tmp_path / "qwen.json").write_text(json.dumps(template | {"model_type": "qwen2"}), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    for name, message in (("qwen.json", "defines model_type 'qwen2', not 'llama'"), ("broken.json", "--template-file")):
        result = qcli.run(qcli.plan("torch-llm-ptq", "llama", template_file=tmp_path / name, **request))
        assert result.exit_code == 2 and message in str(result.error), result.error
    with pytest.raises(ValidationError, match="not an existing file"):
        qcli.plan("torch-llm-ptq", "llama", template_file=tmp_path / "missing.json", **request)


def test_a_recipe_with_a_scalar_algo_is_refused_when_it_is_built() -> None:
    """A Literal alone would pass validation and be split into letters at run time (--algo a w q)."""
    from typing import Annotated, Literal

    from quark.experimental.cli.core.support_matrix import SupportMatrix
    from quark.experimental.cli.subcommands.torch_llm_ptq.template import (
        algo_field,
        kv_cache_field,
        one_or_more,
        scheme_field,
        template_recipe,
    )

    class Scalar(TemplateParams):
        quant_scheme: Literal["int4_wo_128"] = scheme_field()
        algo: Literal["awq"] | None = algo_field()  # type: ignore[assignment]
        kv_cache_dtype: Literal["fp8"] | None = kv_cache_field()

    class Listed(Scalar):
        algo: Annotated[list[Literal["awq"]], one_or_more] | None = algo_field()  # type: ignore[assignment]

    rows = SupportMatrix.product(quant_scheme=["int4_wo_128"], algo=[None], kv_cache_dtype=[None])
    with pytest.raises(ValueError, match="Scalar.algo must be a list of choices"):
        template_recipe("qwen2", Scalar, rows)
    assert template_recipe("qwen2", Listed, rows).name == "qwen2"
