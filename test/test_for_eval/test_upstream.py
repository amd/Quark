# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Each backend's args against the pinned evaluator's own command line and config models.

The comparison and the readers run everywhere. The check against the real evaluators builds
each backend's managed venv, so it runs with QUARK_EVAL_CHECK_UPSTREAM=1 (its own CI job)."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import sysconfig
import textwrap
import uuid
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import Field

from quark_eval.backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, NativeSchema
from quark_eval.backends.nemo import _NOT_LOCAL, _SERVER_ONLY, NemoArgs
from quark_eval.envs import LockedPackage
from quark_eval.host import Host
from quark_eval.registry import BackendRegistry
from quark_eval.upstream import (
    ArgparseCommand,
    ClickCommand,
    PydanticModel,
    SourceLiterals,
    Upstream,
    UpstreamCheck,
    UpstreamOptions,
    checked_pins,
    compare,
    installed_pin,
    schemas,
    unchecked,
)
from quark_eval.upstream_probe import PROBES

CHECK = os.environ.get("QUARK_EVAL_CHECK_UPSTREAM") == "1"
BACKENDS = ["lm-eval", "bfcl", "nemo", "harbor", "pier", "swe-bench"]


# ---- compare ---------------------------------------------------------------------------


class _Fake(Upstream):
    """An upstream whose options are given, so compare needs no interpreter."""

    def __init__(self, options: UpstreamOptions, *, main: bool = True, label: str = "tool run") -> None:
        self.options, self.main, self._label = options, main, label

    @property
    def label(self) -> str:
        return self._label

    def query(self) -> dict[str, Any]:  # pragma: no cover - never run
        raise AssertionError

    def read(self, python: Path) -> UpstreamOptions:
        return self.options


class _Args(BackendArgs):
    refused: ClassVar[dict[str, str]] = {"output": "is set by quark-eval.", "limit": "is not a tool option."}
    short_options: ClassVar[dict[str, str]] = {"n": "num-items"}
    abbreviations: ClassVar[bool] = True

    num_items: int | None = Field(None, alias="num-items")
    seed: int | None = None


def _parts(names: dict[str, tuple[str, ...]], abbreviations: bool = True, **kw: Any) -> list[tuple[Upstream, Any]]:
    source = _Fake(UpstreamOptions(names, abbreviations), **kw)
    return [(source, source.options)]


def test_a_schema_matching_its_upstream_has_no_problems():
    # A refused name the tool does not have (a hint for a common mistake) is fine.
    assert compare(_Args, _parts({"num-items": ("n",), "seed": (), "output": ()})) == []


def test_a_field_the_upstream_does_not_have():
    assert compare(_Args, _parts({"num-items": ("n",), "output": ()})) == ["_Args: 'seed' is not in tool run"]


def test_an_upstream_option_neither_taken_nor_refused():
    problems = compare(_Args, _parts({"num-items": ("n",), "seed": (), "output": (), "verbose": ()}))
    assert problems == ["_Args: tool run has 'verbose', which it neither takes nor refuses"]


def test_short_forms_and_abbreviations_follow_the_main_command():
    upstream = {"num-items": ("x",), "seed": ("s",), "output": ()}
    assert compare(_Args, _parts(upstream, abbreviations=False)) == [
        "_Args: -n is no option in the main command, num-items in short_options",
        "_Args: -s is seed in the main command, missing in short_options",
        "_Args: -x is num-items in the main command, missing in short_options",
        "_Args: abbreviations is True, the main command's False",
    ]


def test_a_second_command_adds_names_but_not_short_forms():
    main = _parts({"num-items": ("n",), "output": ()})
    other = _parts({"seed": ("s",)}, abbreviations=False, main=False, label="tool score")
    assert compare(_Args, main + other) == []


def test_schemas_walks_every_nested_section_once():
    names = [s.__name__ for s in schemas(NemoArgs)]
    assert names == ["NemoArgs", "NemoServices", "NemoModelService", "NemoGeneration", "NemoBenchmark", "NemoOutput"]


class _Section(NativeSchema):
    """A schema the parent's validator applies to values that are not fields of their own."""

    step_limit: int | None = None


class _WithSections(NativeSchema):
    entries: list[str] | None = None
    sections: ClassVar[tuple[type[NativeSchema], ...]] = (_Section, _Section)


def test_schemas_walks_the_sections_a_schema_lists():
    assert [s.__name__ for s in schemas(_WithSections)] == ["_WithSections", "_Section"]


def test_every_builtin_backend_with_args_declares_its_upstream():
    for name in [*BACKENDS, "echo"]:
        schema = BackendRegistry().resolve(name).args_model
        assert bool(schema.upstream) == bool(schema.model_fields), name
        for source in schema.upstream:
            assert json.loads(json.dumps(source.query()))["kind"] in PROBES, source.label


class _Undeclared(BackendAdapter):
    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "undeclared"
    args_model = _Args

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):  # pragma: no cover
        raise AssertionError

    def parse_output(self, request, wl, run_dir):  # pragma: no cover
        raise AssertionError


class _Env:
    def ensure(self) -> Path:
        return Path("python")


class _EmptyArgs(BackendArgs):
    """No fields of its own, but it declares an upstream and refuses one of its options."""

    refused: ClassVar[dict[str, str]] = {"output": "is set by quark-eval."}
    upstream: ClassVar[tuple[Upstream, ...]] = (_Fake(UpstreamOptions({"output": (), "seed": ()}, False)),)


class _NoArgs(BackendArgs):
    pass


class _Empty(_Undeclared):
    name = "empty"
    args_model = _EmptyArgs

    def native_env(self) -> Any:
        return _Env()


def test_an_empty_schema_still_compares_its_declared_upstream():
    assert UpstreamCheck(_Empty()).problems() == [
        "empty: _EmptyArgs: tool run has 'seed', which it neither takes nor refuses"
    ]


def test_an_empty_schema_with_no_upstream_has_nothing_to_check():
    class NoArgs(_Empty):
        args_model = _NoArgs

    assert UpstreamCheck(NoArgs()).problems() == []


def test_a_backend_whose_args_declare_no_upstream_is_reported():
    assert UpstreamCheck(_Undeclared()).problems() == ["undeclared: _Args declares no upstream"]


def test_every_builtin_backend_was_checked_against_the_evaluator_its_lock_pins():
    for name in BACKENDS:
        assert UpstreamCheck(BackendRegistry().resolve(name)).stale() is None


def test_a_pin_is_the_version_and_the_commit_of_a_git_source():
    assert LockedPackage("tool", "2.0", "PyPI").pin == "2.0"
    assert LockedPackage("tool", "2.0.dev0", "git https://github.com/o/tool.git @ d6de81643928").pin == (
        "2.0.dev0 @ d6de81643928"
    )


_TOOL_MODULE = '''
from typing import ClassVar

from quark_eval.backend import BackendArgs
from quark_eval.upstream import Upstream


class ToolArgs(BackendArgs):
    """A backend's args."""

    upstream: ClassVar[tuple[Upstream, ...]] = ()
    checked_against: ClassVar[str] = "1.0"

    seed: int | None = None
'''


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """A backend whose args live in their own module and whose lock pins tool 2.0, so ``record``
    has a source file to write; returns its adapter and that file."""

    def make(module_source: str = _TOOL_MODULE, options: tuple[str, ...] = ("seed",)) -> tuple[Any, Path]:
        module = tmp_path / f"tool_args_{uuid.uuid4().hex}.py"  # a fresh name: imports are cached
        module.write_text(module_source)
        monkeypatch.syspath_prepend(str(tmp_path))
        args = importlib.import_module(module.stem).ToolArgs
        monkeypatch.setattr(args, "upstream", (_Fake(UpstreamOptions(dict.fromkeys(options, ()), False)),))
        (tmp_path / "uv.lock").write_text(
            '[[package]]\nname = "tool"\nversion = "2.0"\nsource = { registry = "https://pypi.org/simple" }\n'
            '[[package]]\nname = "agent"\nversion = "0.5"\nsource = { registry = "https://pypi.org/simple" }\n'
        )

        class Tool(_Empty):
            name = "tool"
            lock = tmp_path
            args_model = args
            info = BackendInfo(summary="", package="tool")

        return Tool(), module

    return make


def _two_tools(adapter: Any) -> Any:
    """``adapter`` as a backend that runs a second evaluator, ``agent``, from the same venv."""

    class TwoTools(type(adapter)):  # type: ignore[misc]
        info = BackendInfo(summary="", packages=("tool", "agent"))

    return TwoTools()


def test_with_two_evaluators_checked_against_names_each_pin(tool):
    adapter, module = tool()
    two = _two_tools(adapter)
    assert UpstreamCheck(two).pinned() == "tool 2.0 + agent 0.5"
    assert UpstreamCheck(two).stale() == (
        "tool: ToolArgs.checked_against is '1.0', but the lock pins tool 2.0 + agent 0.5; "
        f"run `python -m {UpstreamCheck.__module__} --record tool`"
    )
    assert UpstreamCheck(two).record()
    assert 'checked_against: ClassVar[str] = "tool 2.0 + agent 0.5"' in module.read_text()


def test_with_two_evaluators_a_bump_of_the_second_alone_makes_the_args_stale(tool):
    # The main evaluator's pin is unchanged; only the agent moved (0.4 -> 0.5 in the lock).
    adapter, _ = tool(_TOOL_MODULE.replace('"1.0"', '"tool 2.0 + agent 0.4"'))
    assert "but the lock pins tool 2.0 + agent 0.5" in (UpstreamCheck(_two_tools(adapter)).stale() or "")
    adapter, _ = tool(_TOOL_MODULE.replace('"1.0"', '"tool 2.0 + agent 0.5"'))
    assert UpstreamCheck(_two_tools(adapter)).stale() is None


def test_an_evaluator_the_lock_does_not_pin_is_reported_not_ignored(tool):
    # The lock pins tool 2.0 and agent 0.5, but no "other": its pin cannot be checked, so the
    # args are stale whatever checked_against says, and --record refuses rather than skip it.
    source = _TOOL_MODULE.replace('"1.0"', '"tool 1.0 + other 0.5"')
    adapter, module = tool(source)

    class Missing(type(adapter)):  # type: ignore[misc]
        info = BackendInfo(summary="", packages=("tool", "other"))

    check = UpstreamCheck(Missing())
    assert (check.unlocked(), check.pinned()) == (["other"], None)
    assert check.stale() == (
        "tool: info.packages declares other, but its uv.lock does not pin it; "
        "lock every package the backend runs, or drop it from info.packages"
    )
    with pytest.raises(ValueError, match="declares other, but its uv.lock does not pin it"):
        check.record()
    assert module.read_text() == source
    assert UpstreamCheck(_two_tools(adapter)).unlocked() == []


def test_checked_pins_spells_one_pin_alone_and_several_by_name():
    assert checked_pins([("tool", "2.0")]) == "2.0"
    assert checked_pins([("tool", "2.0.dev0 @ d6de81643928"), ("agent", "0.5")]) == (
        "tool 2.0.dev0 @ d6de81643928 + agent 0.5"
    )


def test_a_stale_backend_names_both_pins_and_the_command_that_records_the_new_one(tool):
    adapter, _ = tool()
    assert UpstreamCheck(adapter).stale() == (
        "tool: ToolArgs.checked_against is '1.0', but the lock pins tool 2.0; "
        f"run `python -m {UpstreamCheck.__module__} --record tool`"
    )


def test_record_writes_the_new_pin_when_nothing_differs(tool):
    adapter, module = tool()
    assert UpstreamCheck(adapter).record()
    assert module.read_text() == _TOOL_MODULE.replace(
        'checked_against: ClassVar[str] = "1.0"', 'checked_against: ClassVar[str] = "2.0"'
    )


def test_record_adds_checked_against_after_upstream(tool):
    adapter, module = tool(_TOOL_MODULE.replace('    checked_against: ClassVar[str] = "1.0"\n', ""))
    assert UpstreamCheck(adapter).record()
    assert module.read_text() == _TOOL_MODULE.replace('"1.0"', '"2.0"')


def test_record_writes_nothing_when_the_args_differ_from_the_new_evaluator(tool):
    adapter, module = tool(options=("seed", "output"))
    with pytest.raises(ValueError, match="'output', which it neither takes nor refuses"):
        UpstreamCheck(adapter).record()
    assert module.read_text() == _TOOL_MODULE


def test_record_leaves_an_up_to_date_backend_alone(tool):
    adapter, module = tool(_TOOL_MODULE.replace('"1.0"', '"2.0"'))
    assert not UpstreamCheck(adapter).record()


def test_nested_sections_refuse_like_backend_args():
    class Section(NativeSchema):
        refused: ClassVar[dict[str, str]] = {"dir": "is set by quark-eval."}

    with pytest.raises(ValueError, match="'dir' is set by quark-eval"):
        Section.model_validate({"dir": "/x"})


# ---- readers, against small modules in an interpreter like a backend's -----------------


@pytest.fixture(scope="module")
def python(tmp_path_factory) -> Path:
    """A venv whose site-packages reach the test modules and this environment's packages (click,
    pydantic), so the probes run with ``python -I`` as they do in a backend's venv."""
    root = tmp_path_factory.mktemp("upstream")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / "venv")], check=True)
    python = root / "venv" / Host.current().venv_python
    where = "import sysconfig; print(sysconfig.get_paths()['purelib'])"  # where this OS's venv has it
    site = Path(
        subprocess.run([str(python), "-c", where], capture_output=True, encoding="utf-8", check=True).stdout.strip()
    )
    modules = root / "modules"
    (modules / "toolpkg" / "sub").mkdir(parents=True)
    (modules / "toolcli.py").write_text(
        textwrap.dedent(
            """
            import argparse
            import click
            from pydantic import BaseModel, Field

            def build():
                parser = argparse.ArgumentParser(prog="tool")
                sub = parser.add_subparsers()
                run = sub.add_parser("run", allow_abbrev=False)
                run.add_argument("--num_items", "-n", type=int)
                run.add_argument("--quiet", "--silent", "-q", action="store_true")
                run.add_argument("--version", action="version", version="1")
                run.add_argument("path")
                return parser

            @click.group()
            def app():
                pass

            @app.command()
            @click.option("--num-items", "-n", type=int)
            @click.option("--color/--no-color")
            @click.option("--shout/--no-shout", " /-S")
            @click.argument("config_file")
            def run(num_items, color, shout, config_file):
                pass

            class Config(BaseModel):
                max_items: int = 0
                env_name: str = Field("", alias="env-name")
            """
        )
    )
    (modules / "toolpkg" / "__init__.py").write_text('PATH = "ids_to_run.json"\n')
    (modules / "toolpkg" / "sub" / "env.py").write_text('import os\nTOKEN = os.getenv("TOOL_TOKEN")\n')
    (modules / "toolpkg" / "sub" / "broken.py").write_text("def (:\n")
    # Two installed distributions: a release, and a git install with its commit.
    for dist, version in (("plainpkg", "2.0"), ("gitpkg", "1.0")):
        info = modules / f"{dist}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (modules / "gitpkg-1.0.dist-info" / "direct_url.json").write_text(
        json.dumps(
            {"url": "https://github.com/o/gitpkg.git", "vcs_info": {"vcs": "git", "commit_id": "abcdef1234567890"}}
        )
    )
    (site / "upstream-test.pth").write_text(f"{modules}\n{sysconfig.get_paths()['purelib']}\n")
    return python


def test_argparse_command(python):
    options = ArgparseCommand("toolcli", "build()", ("run",)).read(python)
    assert options == UpstreamOptions({"num_items": ("n",), "quiet": ("q",), "silent": (), "path": ()}, False)


def test_click_command(python):
    options = ClickCommand("toolcli", "app", ("run",)).read(python)
    # A paired option has both names, each with its own short form (`-S` is the short of --no-shout).
    assert options == UpstreamOptions(
        {"num-items": ("n",), "color": (), "no-color": (), "shout": (), "no-shout": ("S",), "config_file": ()}, False
    )


def test_pydantic_model(python):
    assert PydanticModel("toolcli", "Config").read(python) == UpstreamOptions({"max_items": (), "env-name": ()})


def test_source_literals(python):
    names = {"ids": "ids_to_run.json", "TOOL_TOKEN": "TOOL_TOKEN", "OTHER": "OTHER_TOKEN"}
    assert SourceLiterals("toolpkg", names).read(python) == UpstreamOptions({"ids": (), "TOOL_TOKEN": ()})


def test_installed_pin_is_spelled_like_a_locked_one(python, tmp_path):
    assert installed_pin(python, "plainpkg") == "2.0"
    assert installed_pin(python, "gitpkg") == "1.0 @ abcdef123456"
    assert installed_pin(python, "nosuch") is None
    assert installed_pin(tmp_path / "no-python", "plainpkg") is None


class _PlainArgs(BackendArgs):
    checked_against: ClassVar[str] = "1.0"


class _Plain(_Undeclared):
    name = "plain"
    args_model = _PlainArgs
    info = BackendInfo(summary="", package="plainpkg")


def test_an_interpreter_with_another_evaluator_than_the_checked_one_is_reported(python):
    assert unchecked(_Plain(), python) == (
        f"backend 'plain': its args were checked against plainpkg 1.0, but {python} has plainpkg 2.0; "
        "an option they take or refuse may be missing or named differently there."
    )


def test_an_interpreter_without_the_evaluator_is_reported(python, monkeypatch):
    monkeypatch.setattr(_Plain, "info", BackendInfo(summary="", package="nosuch"))
    assert f"but {python} has no nosuch that quark-eval can read;" in (unchecked(_Plain(), python) or "")


def test_an_interpreter_with_the_checked_evaluator_is_not_reported(python, monkeypatch):
    monkeypatch.setattr(_PlainArgs, "checked_against", "2.0")
    assert unchecked(_Plain(), python) is None


def test_with_two_evaluators_an_interpreter_must_have_both_pins(python, monkeypatch):
    monkeypatch.setattr(_Plain, "info", BackendInfo(summary="", packages=("plainpkg", "gitpkg")))
    monkeypatch.setattr(_PlainArgs, "checked_against", "plainpkg 2.0 + gitpkg 1.0 @ abcdef123456")
    assert unchecked(_Plain(), python) is None
    monkeypatch.setattr(_PlainArgs, "checked_against", "plainpkg 2.0 + gitpkg 1.0 @ 000000000000")
    assert unchecked(_Plain(), python) == (
        "backend 'plain': its args were checked against plainpkg 2.0 + gitpkg 1.0 @ 000000000000, but "
        f"{python} has plainpkg 2.0 + gitpkg 1.0 @ abcdef123456; an option they take or refuse may be missing "
        "or named differently there."
    )
    monkeypatch.setattr(_Plain, "info", BackendInfo(summary="", packages=("plainpkg", "nosuch")))
    assert f"but {python} has no nosuch that quark-eval can read;" in (unchecked(_Plain(), python) or "")


def test_args_that_record_no_pin_are_not_reported(python):
    class NoPin(_Plain):
        args_model = _NoArgs

    assert unchecked(NoPin(), python) is None


def test_a_probe_that_fails_names_the_source_and_the_error(python):
    with pytest.raises(RuntimeError, match=r"reading nosuch run with .* failed:\n(.|\n)*ModuleNotFoundError"):
        ClickCommand("nosuch", "app", ("run",)).read(python)


# ---- the real evaluators, in their managed venvs ----------------------------------------

real = pytest.mark.skipif(not CHECK, reason="set QUARK_EVAL_CHECK_UPSTREAM=1 to build the backend venvs and check")


@real
@pytest.mark.parametrize("backend", BACKENDS)
def test_args_match_the_pinned_evaluator(backend):
    assert UpstreamCheck(BackendRegistry().resolve(backend)).problems() == []


def _fields(python: Path, module: str, *models: str) -> set[str]:
    return {name for model in models for name in PydanticModel(module, model).read(python).names}


@real
def test_nemos_server_only_and_not_local_fields_match_its_config_models():
    # Over a user's config_file quark-eval nulls these keys; they are NeMo's, not ours.
    python = BackendRegistry().resolve("nemo").native_env().ensure()
    services = "nemo_evaluator.config.services"
    servers = ("VllmService", "SglangService", "NimService", "DockerModelService", "DynamoService")
    api = _fields(python, services, "ExternalApiService")
    assert set(_SERVER_ONLY) == _fields(python, services, *servers) - api
    clusters = "nemo_evaluator.config.clusters"
    local = _fields(python, clusters, "LocalCluster")
    assert set(_NOT_LOCAL) == _fields(python, clusters, "DockerCluster", "SlurmCluster") - local
