#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test kit for quark-cli recipes: every recipe runs through the CLI and the API with its slow parts faked.

Each recipe family registers a :class:`FamilyFakes` in :data:`FAMILIES`: the function that replaces what
is slow or needs the network (loading a model, calibration data, quantizing, exporting, evaluating) and
the values a request needs besides the allowlist columns. ``test_recipes.py`` then tests every recipe
of the family, so a new recipe needs no test code: every allowlist row runs, a combination outside the
allowlist is refused, its venv is planned and never built, and its examples parse and plan.

A new family adds its fakes here. Fake the functions in ``shared/``: a recipe reaches everything slow
through them, so faking them fakes every recipe of the family at once.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quark.experimental.cli.core.registry import LoadedRecipe
from quark.experimental.cli.shared.calib_data import llm as calib_llm
from quark.experimental.cli.shared.evaluation import perplexity
from quark.experimental.cli.shared.export import safetensors as export_st
from quark.experimental.cli.shared.model_loaders import hf
from quark.experimental.cli.shared.quant_config import llm_template

Calls = dict[str, list[Any]]


@dataclass(frozen=True)
class FamilyFakes:
    install: Callable[[pytest.MonkeyPatch, str], Calls]
    """Replaces the family's slow functions; gets the model type the recipe expects, returns the calls it records."""
    request: Callable[[Path], dict[str, Any]]
    """The values a request needs besides the allowlist columns (paths under the given directory)."""
    artifacts: tuple[str, ...] = ()
    """Artifacts every successful run of the family registers."""


def model_type_of(loaded: LoadedRecipe) -> str:
    """The model type a recipe quantizes: its module's ``TEMPLATE`` (the LLM template it pins), else its name."""
    return str(getattr(importlib.import_module(loaded.module_name), "TEMPLATE", loaded.recipe.name))


def fake_torch_llm(monkeypatch: pytest.MonkeyPatch, model_type: str) -> Calls:
    """``torch-llm-ptq``: no model, dataset, quantization or network; every call is recorded."""
    calls: Calls = {"config": [], "load": [], "calibration": [], "multi_device": [], "data": [], "export": []}

    class FakeQuantizer:
        def __init__(self, config: Any, multi_device: bool = False) -> None:
            calls["multi_device"].append(multi_device)

        def quantize_model(self, model: Any, data: Any) -> Any:
            calls["data"].append(data)
            return model

        def freeze(self, model: Any) -> Any:
            return model

    def load(*args: Any, **kwargs: Any) -> hf.LoadedLLM:
        calls["load"].append(args)
        return hf.LoadedLLM(model=SimpleNamespace(), tokenizer=SimpleNamespace(), model_type=model_type, device="cpu")

    def calibration(*args: Any) -> list[str]:
        calls["calibration"].append(args)
        return ["batch"]

    def config(*args: Any) -> str:
        calls["config"].append(args)
        return "config"

    def export(model: Any, tokenizer: Any, output_dir: Path) -> None:
        calls["export"].append(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "model.safetensors").write_bytes(b"")

    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: model_type)
    monkeypatch.setattr(hf, "read_model_type", lambda model_dir, trust: model_type)
    monkeypatch.setattr(hf, "load_llm", load)
    monkeypatch.setattr(calib_llm, "llm_calibration_loader", calibration)
    monkeypatch.setattr(llm_template, "build_llm_config", config)
    monkeypatch.setattr(llm_template, "needs_calibration_data", lambda config: True)
    monkeypatch.setattr("quark.torch.ModelQuantizer", FakeQuantizer)
    monkeypatch.setattr(export_st, "export_quantized_llm", export)
    monkeypatch.setattr(perplexity, "wikitext_perplexity", lambda model, tokenizer, device: 12.5)
    return calls


FAMILIES: dict[str, FamilyFakes] = {
    "torch-llm-ptq": FamilyFakes(
        install=fake_torch_llm,
        request=lambda root: {"model_dir": "org/model", "output_dir": root / "out"},
        artifacts=("model",),
    ),
}
