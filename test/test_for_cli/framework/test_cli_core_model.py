#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for the quark-cli recipe model: Params, SupportMatrix, Recipe, registry, errors (QUARK-681)."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import Field, field_validator
from pydantic import ValidationError as PydanticValidationError

from quark.experimental.cli.base_cli import BaseQuarkCLICommand
from quark.experimental.cli.core.errors import (
    ConfirmationRequired,
    QuarkCLIError,
    RecipeRunError,
    UnsupportedError,
    ValidationError,
    error_from_dict,
)
from quark.experimental.cli.core.params import Params, add_arguments, parse_params, to_argv, values_from_namespace
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.registry import LoadedRecipe, PackageSource, RecipeRegistry, default_registry
from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.experimental.cli.core.validation import ExistingDir, OutputDir, PositiveInt, QuarkArgumentParser


class DemoParams(Params):
    model_dir: str = Field(description="model")
    quant_scheme: Literal["w_int4", "w_fp8"] = "w_fp8"
    algo: Literal["awq", "gptq"] | None = None
    num_calib_data: PositiveInt = 128
    trust_remote_code: bool = False
    exclude_layers: list[str] | None = None


MATRIX = SupportMatrix.product(quant_scheme=["w_fp8"], algo=[None]) | SupportMatrix.product(
    quant_scheme=["w_int4"], algo=["awq", "gptq"]
)


# --- SupportMatrix ---------------------------------------------------------------------------


def test_matrix_product_union_exclude() -> None:
    assert len(MATRIX) == 3
    assert MATRIX.keys == ("quant_scheme", "algo")
    assert len(MATRIX.exclude(algo="gptq")) == 2


def test_matrix_check_is_pure_and_ranks_near_matches() -> None:
    assert MATRIX.check({"quant_scheme": "w_int4", "algo": "awq"}).ok
    result = MATRIX.check({"quant_scheme": "w_fp8", "algo": "gptq"})
    assert not result.ok
    # Both one-column-away rows rank ahead of the two-columns-away one.
    assert result.near_matches[-1] == {"quant_scheme": "w_int4", "algo": "awq"}
    with pytest.raises(UnsupportedError) as excinfo:
        result.raise_if_unsupported()
    assert excinfo.value.exit_code == 3
    assert excinfo.value.near_matches


def test_matrix_rejects_ragged_rows_and_reports_bad_columns() -> None:
    with pytest.raises(ValueError):
        SupportMatrix([{"a": 1}, {"b": 2}])
    problems = SupportMatrix([{"quant_scheme": "bogus", "nope": 1}]).problems(DemoParams)
    assert any("nope" in p for p in problems)
    assert any("bogus" in p for p in problems)


@pytest.mark.parametrize("seed", range(20))
def test_matrix_blocks_cover_exactly_the_rows(seed: int) -> None:
    import random

    rng = random.Random(seed)
    axes = {"quant_scheme": ["fp8", "int8", "int4"], "algo": [None, "awq", "gptq"], "kv": [None, "fp8"]}
    full = SupportMatrix.product(**axes).rows
    matrix = SupportMatrix(rng.sample(full, rng.randint(1, len(full))))
    blocks = matrix.blocks()
    covered = [row for block in blocks for row in SupportMatrix.product(**block).rows]
    assert sorted(map(str, covered)) == sorted(map(str, matrix.rows))  # every row once, nothing else
    assert len(blocks) <= len(matrix)


def test_matrix_renders_rst_and_markdown() -> None:
    assert MATRIX.to_rst().startswith(".. list-table::")
    assert "| quant_scheme | algo |" in MATRIX.to_markdown()


# --- Params ----------------------------------------------------------------------------------


def _parse(argv: list[str], params_cls: type[Params] = DemoParams) -> argparse.Namespace:
    parser = QuarkArgumentParser(prog="t")
    add_arguments(parser, params_cls)
    return parser.parse_args(argv)


def test_params_flags_are_kebab_case_and_defaults_come_from_the_model() -> None:
    ns = _parse(["--model-dir", "m", "--quant-scheme", "w_int4", "--algo", "awq", "--trust-remote-code"])
    values = values_from_namespace(ns, DemoParams)
    assert "num_calib_data" not in values
    params = parse_params(DemoParams, values)
    assert params.num_calib_data == 128 and params.trust_remote_code is True


def test_params_list_and_negative_bool() -> None:
    ns = _parse(["--model-dir", "m", "--exclude-layers", "lm_head", "*gate", "--no-trust-remote-code"])
    params = parse_params(DemoParams, values_from_namespace(ns, DemoParams))
    assert params.exclude_layers == ["lm_head", "*gate"] and params.trust_remote_code is False


def test_params_validation_names_the_flag_for_cli_and_api() -> None:
    with pytest.raises(ValidationError) as excinfo:
        parse_params(DemoParams, {"model_dir": "m", "num_calib_data": 0})
    assert excinfo.value.exit_code == 2
    assert "--num-calib-data (num_calib_data)" in excinfo.value.user_message


def test_argparse_errors_become_validation_errors() -> None:
    with pytest.raises(ValidationError):
        _parse(["--model-dir", "m", "--quant-scheme", "bogus"])


def test_to_argv_round_trips() -> None:
    params = parse_params(DemoParams, {"model_dir": "m", "algo": "awq", "quant_scheme": "w_int4"})
    argv = to_argv(params)
    assert argv == ["--model-dir", "m", "--quant-scheme", "w_int4", "--algo", "awq"]
    again = parse_params(DemoParams, values_from_namespace(_parse(argv), DemoParams))
    assert again == params


def test_unsupported_field_type_is_rejected() -> None:
    class Bad(Params):
        mapping: dict[str, int] = {}

    with pytest.raises(TypeError):
        add_arguments(argparse.ArgumentParser(), Bad)


# --- Recipe -----------------------------------------------------------------------------------


def test_recipe_validates_name_and_matrix_on_creation() -> None:
    with pytest.raises(ValueError, match="kebab-case"):
        Recipe(name="Bad_Name", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None)
    with pytest.raises(ValueError, match="not a field"):
        Recipe(name="ok", summary="", params=DemoParams, support=SupportMatrix([{"x": 1}]), run=lambda p, c: None)
    with pytest.raises(ValueError, match="reserved device name"):
        Recipe(name="nul", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None)
    with pytest.raises(ValueError, match="accelerator extra"):
        Recipe(name="ok", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None, extras=("rocm",))
    described = Recipe(name="ok", summary="s", params=DemoParams, support=MATRIX, run=lambda p, c: None).describe()
    assert "model_dir" in described["params_schema"]["properties"]


# --- errors -----------------------------------------------------------------------------------


def test_errors_round_trip_through_json_shape() -> None:
    err = UnsupportedError("no", near_matches=[{"a": 1}])
    back = error_from_dict(err.to_dict())
    assert isinstance(back, UnsupportedError) and back.near_matches == [{"a": 1}]
    assert isinstance(error_from_dict({"type": "Unknown", "message": "x"}), RecipeRunError)
    assert ConfirmationRequired.exit_code == 4 and RecipeRunError.exit_code == 5


# --- registry ---------------------------------------------------------------------------------

FIXTURES = RecipeRegistry([PackageSource("test_for_cli.framework.fixture_recipes")])


def test_registry_lists_without_importing_and_loads_recipes() -> None:
    assert FIXTURES.subcommands() == ["demo"]
    assert FIXTURES.recipes("demo") == ["echo", "fail-hard"]
    loaded = FIXTURES.load("demo", "echo")
    assert loaded.recipe.name == "echo"
    assert loaded.module_name.endswith("demo.echo.recipe")
    assert loaded.project == loaded.directory.parent
    assert (loaded.project / "uv.lock").is_file()


def test_registry_suggests_close_names() -> None:
    with pytest.raises(ValidationError, match="Did you mean: echo"):
        FIXTURES.load("demo", "ecko")
    with pytest.raises(ValidationError, match="Unknown subcommand"):
        FIXTURES.load("nope", "echo")


def test_default_registry_holds_the_shipped_recipes_and_skill_commands() -> None:
    registry = default_registry()
    assert "torch-llm-ptq" in registry.subcommands()
    assert "llama" in registry.recipes("torch-llm-ptq")
    assert "skill" in registry.subcommands()  # the bundled skills' commands


# --- the rest of the contract -----------------------------------------------------------------


def test_run_context_records_events_artifacts_and_metrics(tmp_path: Path) -> None:
    ctx = RunContext(tmp_path)
    ctx.progress("calibrating", samples=2)
    ctx.artifact("model", tmp_path / "model")
    ctx.metric("perplexity", 3)
    merged = ctx.merge(RecipeResult(metrics={"accuracy": 0.5}))
    assert merged.artifacts == {"model": str(tmp_path / "model")}
    assert merged.metrics == {"perplexity": 3.0, "accuracy": 0.5}
    assert ctx.merge(None).metrics == {"perplexity": 3.0}
    lines = (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["progress", "artifact", "metric"]


class DirParams(Params):
    source: ExistingDir
    output: OutputDir


def test_directory_field_types(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "a-file").write_text("x", encoding="utf-8")
    assert DirParams(source=tmp_path / "src", output=tmp_path / "new" / "deeper").output == tmp_path / "new" / "deeper"
    assert DirParams(source=tmp_path / "src", output=tmp_path / "src").output == tmp_path / "src"
    with pytest.raises(PydanticValidationError, match="not an existing directory"):
        DirParams(source=tmp_path / "missing", output=tmp_path / "out")
    with pytest.raises(PydanticValidationError, match="not a directory"):
        DirParams(source=tmp_path / "src", output=tmp_path / "a-file")
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    with pytest.raises(PydanticValidationError, match="not writable"):
        DirParams(source=tmp_path / "src", output=tmp_path / "src")
    with pytest.raises(PydanticValidationError, match="cannot create"):
        DirParams(source=tmp_path / "src", output=tmp_path / "new")


def test_list_and_bool_flags_round_trip() -> None:
    class Sizes(Params):
        sizes: list[PositiveInt] | None = None
        fast: bool = True

    values = values_from_namespace(_parse(["--sizes", "1", "2", "--no-fast"], Sizes), Sizes)
    params = parse_params(Sizes, values)
    assert params == Sizes(sizes=[1, 2], fast=False)
    assert to_argv(params) == ["--sizes", "1", "2", "--no-fast"]
    assert to_argv(DemoParams(model_dir="m", trust_remote_code=True)) == ["--model-dir", "m", "--trust-remote-code"]

    class Nested(Params):
        items: list[dict[str, int]]

    with pytest.raises(TypeError, match="list items"):
        add_arguments(argparse.ArgumentParser(), Nested)


def test_check_result_and_matrix_helpers() -> None:
    ok = MATRIX.check(DemoParams(model_dir="m"))
    assert ok.message().startswith("Supported:") and ok.to_dict()["ok"]
    ok.raise_if_unsupported()
    assert list(MATRIX) == MATRIX.rows
    empty = SupportMatrix([])
    assert "No supported combinations" in empty.to_markdown() and "No supported combinations" in empty.to_rst()


def test_base_command_hooks() -> None:
    class Cmd(BaseQuarkCLICommand):
        @staticmethod
        def register_subcommand(parser: argparse.ArgumentParser) -> None:
            pass

        def run(self) -> None:
            pass

    with pytest.raises(ValidationError, match="Unknown arguments"):
        Cmd(QuarkArgumentParser(prog="x"), argparse.Namespace(), ["--nope"])


def test_registry_reports_broken_recipe_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = f"qcli_broken_{uuid.uuid4().hex[:8]}"
    sources = {
        "imports-heavy": "import no_such_heavy_package_xyz\n",
        "no-recipe": "x = 1\n",
        "misnamed": (
            "from quark.experimental.cli.core.recipe import Recipe\n"
            "from quark.experimental.cli.core.params import Params\n"
            "from quark.experimental.cli.core.support_matrix import SupportMatrix\n"
            "recipe = Recipe(name='other', summary='', params=Params, support=SupportMatrix([{}]), run=lambda p, c: None)\n"
        ),
    }
    for name, source in sources.items():
        (tmp_path / package / "sub" / name.replace("-", "_")).mkdir(parents=True)
        (tmp_path / package / "sub" / name.replace("-", "_") / "recipe.py").write_text(source, encoding="utf-8")
    (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    registry = RecipeRegistry([PackageSource(package)])
    with pytest.raises(QuarkCLIError, match="cannot be imported"):
        registry.load("sub", "imports-heavy")
    with pytest.raises(QuarkCLIError, match="must define 'recipe = Recipe"):
        registry.load("sub", "no-recipe")
    with pytest.raises(QuarkCLIError, match="declares name 'other'"):
        registry.load("sub", "misnamed")


def test_sources_that_are_not_packages_list_nothing(tmp_path: Path) -> None:
    for package in ("no_such_top_level_xyz", "no_such_top_level_xyz.sub", "json.decoder"):
        assert PackageSource(package).subcommands() == []
    recipe = Recipe(name="x", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None)
    assert LoadedRecipe("s", recipe, "m", tmp_path / "fam" / "x").project is None


# --- review fixes (Copilot review of #6810) ---------------------------------------------------


def test_cli_extra_requires_pydantic_v2() -> None:
    import tomllib

    pyproject = Path(__file__).resolve().parents[3] / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("not run from a source checkout")
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert "pydantic>=2" in extras["cli"]


def test_defaults_are_validated_like_given_values() -> None:
    class Counted(Params):
        count: PositiveInt = 0

    with pytest.raises(PydanticValidationError):
        Counted()


@pytest.mark.parametrize("choices", [Literal[1, "auto"], Literal[True, False]])
def test_literals_the_cli_cannot_parse_are_rejected(choices: Any) -> None:
    mixed = type("Mixed", (Params,), {"__annotations__": {"mode": choices}, "__module__": __name__})
    with pytest.raises(TypeError, match="Literal choices"):
        add_arguments(argparse.ArgumentParser(), mixed)


def test_integer_literals_parse_as_integers() -> None:
    class Bits(Params):
        bits: Literal[4, 8] = 8

    assert parse_params(Bits, values_from_namespace(_parse(["--bits", "4"], Bits), Bits)).bits == 4


def round_trip(params: Params) -> Params:
    argv = to_argv(params)
    return parse_params(type(params), values_from_namespace(_parse(argv, type(params)), type(params)))


def test_empty_lists_and_list_defaults_round_trip() -> None:
    params = DemoParams(model_dir="m", exclude_layers=[])
    assert to_argv(params) == ["--model-dir", "m", "--exclude-layers"]
    assert round_trip(params) == params

    class Layers(Params):
        layers: list[str] = Field(default_factory=list, description="layers")

    # A factory's value is always given: on replay, a factory may return something else.
    assert to_argv(Layers()) == ["--layers"] and round_trip(Layers(layers=["a"])) == Layers(layers=["a"])


def test_option_looking_values_round_trip() -> None:
    params = DemoParams(model_dir="--help", exclude_layers=["lm_head", "--help", "-x"])
    argv = to_argv(params)
    assert "--model-dir=--help" in argv and "--exclude-layers=--help" in argv
    assert round_trip(params) == params


def test_none_that_omission_cannot_express_is_reported() -> None:
    class Algo(Params):
        algo: Literal["awq", "gptq"] | None = "awq"

    assert to_argv(DemoParams(model_dir="m", algo=None)) == ["--model-dir", "m"]
    with pytest.raises(ValueError, match="cannot be given on the command line"):
        to_argv(Algo(algo=None))


def test_percent_signs_in_help_text() -> None:
    class Ratio(Params):
        keep: PositiveInt = Field(default=10, description="keep 10% of the data")

    parser = QuarkArgumentParser(prog="t")
    add_arguments(parser, Ratio)
    assert "keep 10% of the data" in parser.format_help()
    assert Ratio.model_json_schema()["properties"]["keep"]["description"] == "keep 10% of the data"


def test_recipe_metadata_cannot_break_or_overwrite_events(tmp_path: Path) -> None:
    ctx = RunContext(tmp_path)
    ctx.progress("step", kind="custom", time=1, message="other")
    (event,) = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert event["kind"] == "progress" and event["message"] == "step" and event["time"] != 1


def _package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipes: dict[str, str]) -> str:
    package = f"qcli_review_{uuid.uuid4().hex[:8]}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("", encoding="utf-8")
    for folder, source in recipes.items():
        (tmp_path / package / "sub" / folder).mkdir(parents=True)
        (tmp_path / package / "sub" / folder / "recipe.py").write_text(source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return package


ECHO_RECIPE = (
    "from quark.experimental.cli.core.recipe import Recipe\n"
    "from quark.experimental.cli.core.params import Params\n"
    "from quark.experimental.cli.core.support_matrix import SupportMatrix\n"
    "recipe = Recipe(name='{name}', summary='', params=Params, support=SupportMatrix([{{}}]), run=lambda p, c: None)\n"
)


def test_folders_that_are_not_module_names_are_not_listed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = _package(tmp_path, monkeypatch, {"good_one": ECHO_RECIPE.format(name="good-one"), "bad-one": "x = 1\n"})
    registry = RecipeRegistry([PackageSource(package)])
    assert registry.recipes("sub") == ["good-one"]
    assert registry.load("sub", "good-one").recipe.name == "good-one"


def test_invalid_declarations_and_syntax_errors_are_load_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = _package(tmp_path, monkeypatch, {"bad_name": ECHO_RECIPE.format(name="Bad_Name"), "broken": "def (:\n"})
    registry = RecipeRegistry([PackageSource(package)])
    with pytest.raises(QuarkCLIError, match="cannot be loaded: ValueError"):
        registry.load("sub", "bad-name")
    with pytest.raises(QuarkCLIError, match="cannot be loaded: SyntaxError"):
        registry.load("sub", "broken")


def test_a_pyproject_without_its_lock_is_an_error(tmp_path: Path) -> None:
    recipe = Recipe(name="x", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None)
    (tmp_path / "fam" / "x").mkdir(parents=True)
    for directory in (tmp_path / "fam", tmp_path / "fam" / "x"):
        (directory / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (tmp_path / "fam" / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    with pytest.raises(QuarkCLIError, match="no uv.lock"):
        LoadedRecipe("s", recipe, "m", tmp_path / "fam" / "x").project  # noqa: B018


def test_matrix_cells_are_never_shared_with_callers() -> None:
    cell = ["q_proj"]
    matrix = SupportMatrix([{"layers": cell}])
    cell.append("k_proj")
    matrix.rows[0]["layers"].append("v_proj")
    assert matrix.rows == [{"layers": ["q_proj"]}]
    assert not matrix.check({"layers": ["q_proj", "v_proj"]}).ok


def test_exclude_rejects_unknown_columns() -> None:
    with pytest.raises(ValueError, match="unknown columns"):
        MATRIX.exclude(algorithm="gptq")
    assert len(MATRIX.exclude(algo="gptq")) == len(MATRIX) - 1


def test_a_missing_column_is_not_none() -> None:
    assert not SupportMatrix.product(algo=[None]).check({}).ok
    assert SupportMatrix.product(algo=[None]).check({"algo": None}).ok


def test_matrix_values_must_survive_field_validation_unchanged() -> None:
    class Calib(Params):
        num: PositiveInt = 8

    assert any("not accepted" in p for p in SupportMatrix([{"num": 0}]).problems(Calib))
    assert any("becomes 1; write 1" in p for p in SupportMatrix([{"num": "1"}]).problems(Calib))
    assert SupportMatrix([{"num": 1}]).problems(Calib) == []


def test_matrix_problems_checks_each_column_by_its_own_field() -> None:
    # A column's values must not leak into the check of the next column.
    class Flags(Params):
        shout: bool = False
        mode: Literal["lower", "upper"] = "lower"

    class Names(Params):
        algo: Literal["xalgo"] = "xalgo"
        al: Literal["a"] = "a"

    assert SupportMatrix.product(shout=[False], mode=["lower"]).problems(Flags) == []
    assert SupportMatrix.product(algo=["xalgo"], al=["a"]).problems(Names) == []


def test_output_dir_under_a_file_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "checkpoint").write_text("x", encoding="utf-8")
    with pytest.raises(PydanticValidationError, match="cannot create"):
        DirParams(source=tmp_path / "src", output=tmp_path / "checkpoint" / "output")


def test_error_details_cannot_change_the_errors_type_or_code() -> None:
    shaped = ValidationError("bad", type="ValueError", exit_code=0, message="other").to_dict()
    assert (shaped["type"], shaped["exit_code"], shaped["message"]) == ("ValidationError", 2, "bad")
    assert isinstance(error_from_dict(shaped), ValidationError)


def test_default_factories_needing_data_are_not_called_for_help_or_argv() -> None:
    class Derived(Params):
        model_dir: str = Field(description="model")
        output_dir: str = Field(default_factory=lambda data: data["model_dir"] + "-out", description="output")

    parser = QuarkArgumentParser(prog="t")
    add_arguments(parser, Derived)
    assert "output" in parser.format_help()
    params = Derived(model_dir="m")
    assert to_argv(params) == ["--model-dir", "m", "--output-dir", "m-out"] and round_trip(params) == params


def test_values_no_flag_can_express_are_reported() -> None:
    class Items(Params):
        items: list[str | None] = []

    with pytest.raises(ValueError, match="a None item cannot be given"):
        to_argv(Items(items=[None]))
    mixed = type("Mixed", (Params,), {"__annotations__": {"pair": tuple[int, str]}, "__module__": __name__})
    with pytest.raises(TypeError, match="tuple items of different types"):
        add_arguments(argparse.ArgumentParser(), mixed)

    class Sizes(Params):
        sizes: tuple[int, ...] = ()

    assert round_trip(Sizes(sizes=(1, 2))) == Sizes(sizes=(1, 2))


def test_recipe_names_are_package_names_and_fields_have_no_alias() -> None:
    with pytest.raises(ValueError, match="starting with a letter"):
        Recipe(name="4bit", summary="", params=DemoParams, support=MATRIX, run=lambda p, c: None)

    class Aliased(Params):
        model_dir: str = Field(alias="model")

    with pytest.raises(ValueError, match="field 'model_dir' has an alias"):
        Recipe(name="ok", summary="", params=Aliased, support=SupportMatrix([{}]), run=lambda p, c: None)


@pytest.mark.parametrize("fields", [("quant_scheme",), ("*",)])
def test_support_columns_cannot_have_field_validators(fields: tuple[str, ...]) -> None:
    class Lowered(DemoParams):
        @field_validator(*fields, mode="before")
        @classmethod
        def lower(cls, value: Any) -> Any:
            return value.lower() if isinstance(value, str) else value

    assert any("column 'quant_scheme' has a field validator" in p for p in MATRIX.problems(Lowered))


def test_a_dangling_link_is_not_an_output_directory(tmp_path: Path) -> None:
    try:
        (tmp_path / "link").symlink_to(tmp_path / "missing", target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symbolic links")
    (tmp_path / "src").mkdir()
    for output in (tmp_path / "link", tmp_path / "link" / "out"):
        with pytest.raises(PydanticValidationError, match="not a directory|cannot create"):
            DirParams(source=tmp_path / "src", output=output)
